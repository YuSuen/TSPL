import collections
import logging
import os
import time
import torch
import torch.nn as nn
import numpy as np
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
from torch.nn import functional as F
from loss.supcontrast import SupConLoss
from evaluation import test, test_prcc
from loss.softmax_loss import CrossEntropyLabelSmooth
from loss.triplet_loss import SoftTripletLoss_vallia

import warnings
warnings.filterwarnings('ignore')

def do_train_stage2(cfg,
             model,
             center_criterion,
             train_loader_stage2,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_query, local_rank):
    log_period = cfg.SOLVER.STAGE2.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.STAGE2.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.STAGE2.EVAL_PERIOD
    instance = cfg.DATALOADER.NUM_INSTANCE

    device = "cuda"
    epochs = cfg.SOLVER.STAGE2.MAX_EPOCHS

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)  
            num_classes = model.module.num_classes
        else:
            num_classes = model.num_classes

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()
    xent = SupConLoss(device)
    
    # train
    import time
    from datetime import timedelta
    all_start_time = time.monotonic()

    # train
    batch = cfg.SOLVER.STAGE2.IMS_PER_BATCH
    i_ter = num_classes // batch
    left = num_classes-batch* (num_classes//batch)
    if left != 0 :
        i_ter = i_ter+1
    text_features = []
    with torch.no_grad():
        for i in range(i_ter):
            if i+1 != i_ter:
                l_list = torch.arange(i*batch, (i+1)* batch)
            else:
                l_list = torch.arange(i*batch, num_classes)
            with amp.autocast(enabled=True):
                text_feature = model(label = l_list, get_text = True)
            text_features.append(text_feature.cpu())
        text_features = torch.cat(text_features, 0).cuda()

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()

        scheduler.step()

        model.train()
        for n_iter, (img, vid, target_cam, target_view) in enumerate(train_loader_stage2):
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            img = img.to(device)
            target = vid.to(device)
            if cfg.MODEL.SIE_CAMERA:
                target_cam = target_cam.to(device)
            else: 
                target_cam = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            with amp.autocast(enabled=True):
                score, feat, image_features = model(x = img, label = target, cam_label=target_cam, view_label=target_view)
                logits = image_features @ text_features.t()
                loss = loss_fn(score, feat, target, target_cam, logits)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()

            acc = (logits.max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img.shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader_stage2),
                                    loss_meter.avg, acc_meter.avg, scheduler.get_lr()[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader_stage2.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                        with torch.no_grad():
                            img = img.to(device)
                            if cfg.MODEL.SIE_CAMERA:
                                camids = camids.to(device)
                            else: 
                                camids = None
                            if cfg.MODEL.SIE_VIEW:
                                target_view = target_view.to(device)
                            else: 
                                target_view = None
                            feat = model(img, cam_label=camids, view_label=target_view)
                            evaluator.update((feat, vid, camid))
                    cmc, mAP, _, _, _, _, _ = evaluator.compute()
                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    torch.cuda.empty_cache()
            else:
                model.eval()
                for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                    with torch.no_grad():
                        img = img.to(device)
                        if cfg.MODEL.SIE_CAMERA:
                            camids = camids.to(device)
                        else: 
                            camids = None
                        if cfg.MODEL.SIE_VIEW:
                            target_view = target_view.to(device)
                        else: 
                            target_view = None
                        feat = model(img, cam_label=camids, view_label=target_view)
                        evaluator.update((feat, vid, camid))
                cmc, mAP, _, _, _, _, _ = evaluator.compute()
                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("mAP: {:.1%}".format(mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                torch.cuda.empty_cache()

    all_end_time = time.monotonic()
    total_time = timedelta(seconds=all_end_time - all_start_time)
    logger.info("Total running time: {}".format(total_time))
    # print(cfg.OUTPUT_DIR)

def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)

    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []

    for n_iter, (img, pid, camid, camids, target_view, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            img = img.to(device)
            if cfg.MODEL.SIE_CAMERA:
                camids = camids.to(device)
            else: 
                camids = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            feat = model(img, cam_label=camids, view_label=target_view)
            evaluator.update((feat, pid, camid))
            img_path_list.extend(imgpath)


    cmc, mAP, _, _, _, _, _ = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    return cmc[0], cmc[4]

def do_train_stage2_cc(cfg,
                    model,
                    center_criterion,
                    train_loader_stage2_cc,
                    train_loader_stage2_sc,
                    galleryloader,
                    queryloader,
                    optimizer,
                    optimizer_center,
                    scheduler,
                    loss_fn,
                    num_query,
                    local_rank,
                    pid2clothes
                       ):
    log_period = cfg.SOLVER.STAGE2.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.STAGE2.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.STAGE2.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.STAGE2.MAX_EPOCHS

    logger = logging.getLogger("transreid.training")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1:
            logger.info('Using {} GPUs for training'.format(torch.cuda.device_count()))
            if cfg.MODEL.DIST_TRAIN:
                model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
            else:
                model = nn.DataParallel(model)
            num_classes = model.module.num_classes
            clt_classes = model.module.clothes_num 
        else:
            clt_classes = model.clothes_num
            num_classes = model.num_classes

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    acc_meter_cc = AverageMeter()
    acc_meter_sc = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()

    triplet = SoftTripletLoss_vallia(cfg.SOLVER.MARGIN).to(device)
    ce_criterion = CrossEntropyLabelSmooth(num_classes=num_classes).to(device)

    # train
    import time
    from datetime import timedelta
    all_start_time = time.monotonic()

    feat_sc = collections.defaultdict(list)
    feat_cc = collections.defaultdict(list)
    sc_cid = train_loader_stage2_sc.loader.sampler.cids
    p2c_dict = {i: np.nonzero(row)[0].tolist() for i, row in enumerate(pid2clothes)}

    text_features_cc = torch.zeros(num_classes, 512)
    text_features_sc = torch.zeros(num_classes, 512)

    with torch.no_grad():
        for pid in p2c_dict:
            for cid in p2c_dict[pid]:
                cid_ = torch.tensor([cid])
                pid_ = torch.tensor([pid])
                with amp.autocast(enabled=True):
                    text_feature_sc = model(label=pid_, clt_label=cid_, get_text=True, task_input='SC')
                    text_feature_cc = model(label=pid_, clt_label=cid_, get_text=True, task_input='CC')
                if cid in sc_cid:
                    text_features_sc[pid] = text_feature_sc
                feat_cc[pid].append(text_feature_cc)
            text_features_cc[pid] = torch.stack(feat_cc[pid]).mean(0)

    for epoch in range(1, epochs + 1):
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        scheduler.step()
        model.train()
        train_iters = 200
        if cfg.DATASETS.NAMES in ['ltcc', 'prcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange']:
            for n_iter in range(train_iters):
                optimizer.zero_grad()
                optimizer_center.zero_grad()
                iter_cc = train_loader_stage2_cc.next()
                iter_sc = train_loader_stage2_sc.next()

                img_cc, vid_cc, target_cam_cc, clothes_id_cc = iter_cc[0], iter_cc[1], iter_cc[2], iter_cc[3]
                img_sc, vid_sc, target_cam_sc, clothes_id_sc = iter_sc[0], iter_sc[1], iter_sc[2], iter_sc[3]

                img = range_spbn(img_cc, img_sc).to(device)
                target = range_spbn(vid_cc, vid_sc).to(device)
                clt_target = range_spbn(clothes_id_cc, clothes_id_sc).to(device)
                target_cam = range_spbn(target_cam_cc, target_cam_sc).to(device)

                if cfg.MODEL.SIE_CAMERA:
                    target_cam = target_cam.to(device)
                else:
                    target_cam = None
                target_view = None
                with amp.autocast(enabled=True):

                    scores, feats, image_features = model(x=img, label=target, cam_label=target_cam,
                                                        view_label=target_view)

                    ID_LOSS = [ce_criterion(scor, target) for scor in scores[0:]]
                    loss1 = sum(ID_LOSS) * cfg.MODEL.ID_LOSS_WEIGHT
                    TRI_LOSS = [triplet(f, f, target, clt_target)[0] for f in feats[0:]]
                    loss2 = sum(TRI_LOSS)

                    if cfg.MODEL.DIST_TRAIN:
                        image_features_c, image_features_s = derange_spbn(image_features, [img_cc.size(0), img_sc.size(0)])
                    else:
                        image_features_c, image_features_s = derange_spbn(image_features)
                    text_features_cc = text_features_cc.to(device)
                    text_features_sc = text_features_sc.to(device)
                    logits_c = image_features_c @ text_features_cc.t()
                    logits_s = image_features_s @ text_features_sc.t()
                    loss3 = ce_criterion(logits_c, vid_cc.cuda()) + ce_criterion(logits_s, vid_sc.cuda())
                    # loss3 = F.cross_entropy(logits_c, vid_cc.cuda()) + F.cross_entropy(logits_s, vid_sc.cuda())
                    loss = loss1 + loss2 + loss3

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if 'center' in cfg.MODEL.METRIC_LOSS_TYPE: # False
                    for param in center_criterion.parameters():
                        param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                    scaler.step(optimizer_center)
                    scaler.update()

                acc_cc = (logits_c.max(1)[1] == vid_cc.cuda()).float().mean()
                acc_sc = (logits_s.max(1)[1] == vid_sc.cuda()).float().mean()
                loss_meter.update(loss.item(), img.shape[0])
                acc_meter_cc.update(acc_cc, 1)
                acc_meter_sc.update(acc_sc, 1)

                torch.cuda.synchronize()
                if cfg.MODEL.DIST_TRAIN:
                    if dist.get_rank()==0:
                        if (n_iter + 1) % log_period == 0:
                            logger.info(
                                "Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc_cc: {:.3f}, Acc_sc: {:.3f}, Base Lr: {:.2e}"
                                .format(epoch, (n_iter + 1), len(train_loader_stage2_cc),
                                        loss_meter.avg, acc_meter_cc.avg, acc_meter_sc.avg,
                                        scheduler.get_lr()[0]))
                    else:
                        pass
                else:
                    if (n_iter + 1) % log_period == 0:
                        logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc_cc: {:.3f}, Acc_sc: {:.3f}, Base Lr: {:.2e}"
                                    .format(epoch, (n_iter + 1), len(train_loader_stage2_cc),
                                            loss_meter.avg, acc_meter_cc.avg, acc_meter_sc.avg, scheduler.get_lr()[0]))
        else:
            pass

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                pass

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank()==0:
                    model.eval()
                    if cfg.DATASETS.NAMES == 'prcc':
                        queryloader_same, queryloader_diff = queryloader[0], queryloader[1]
                        rank1 = test_prcc(cfg, model, queryloader_same, queryloader_diff, galleryloader, task_input='CC')
                        test_prcc(cfg, model, queryloader_same, queryloader_diff, galleryloader, task_input='SC')
                    else:
                        rank1 = test(cfg, model, queryloader, galleryloader, task_input='CC')
                        test(cfg, model, queryloader, galleryloader, task_input='SC')

                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("Rank-1: {:.1%}".format(rank1))
                    torch.cuda.empty_cache()
                else:
                    pass
            else:
                model.eval()
                if cfg.DATASETS.NAMES == 'prcc':
                    queryloader_same, queryloader_diff = queryloader[0], queryloader[1]
                    rank1 = test_prcc(cfg, model, queryloader_same, queryloader_diff, galleryloader, task_input='CC')
                    test_prcc(cfg, model, queryloader_same, queryloader_diff, galleryloader, task_input='SC')
                else:
                    rank1 = test(cfg, model, queryloader, galleryloader, task_input='CC')
                    test(cfg, model, queryloader, galleryloader, task_input='SC')

                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("Rank-1: {:.1%}".format(rank1))
                torch.cuda.empty_cache()

    all_end_time = time.monotonic()
    total_time = timedelta(seconds=all_end_time - all_start_time)
    logger.info("Total running time: {}".format(total_time))


def derange_spbn(f_out, sections=None):
    device_num = torch.cuda.device_count()
    f_out = f_out.view(device_num, -1, f_out.size(-1))
    if sections!=None:
        f_out_s, f_out_t = torch.split(f_out, [sections[0] // 2, sections[1] // 2], dim=1)
    else:
        f_out_s, f_out_t = f_out.split(f_out.size(1) // 2, dim=1)

    f_out_s, f_out_t = f_out_s.contiguous().view(-1, f_out.size(-1)), f_out_t.contiguous().view(-1, f_out.size(-1))
    return f_out_s, f_out_t

def range_spbn(inputs_1_s, inputs_1_t):
    device_num = torch.cuda.device_count()
    if len(inputs_1_s.size())==1:
        def reshape(inputs):
            return inputs.view(device_num, -1)

        inputs_1_s, inputs_1_t = reshape(inputs_1_s), reshape(inputs_1_t)
        inputs = torch.cat((inputs_1_s, inputs_1_t), 1).view(-1)
        return inputs

    if len(inputs_1_s.size())==4:
        B, C, H, W = inputs_1_s.size()

        def reshape(inputs):
            return inputs.view(device_num, -1, C, H, W)

        inputs_1_s, inputs_1_t = reshape(inputs_1_s), reshape(inputs_1_t)
        inputs = torch.cat((inputs_1_s, inputs_1_t), 1).view(-1, C, H, W)
        return inputs