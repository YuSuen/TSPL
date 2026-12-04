import os
from config import cfg
import argparse
from datasets.make_dataloader_clipreid import make_dataloader
from model.make_model_clipreid import make_model
from utils.logger import setup_logger
from evaluation import test, test_prcc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="./configs/person/vit_clipreid_384.yml", help="path to config file", type=str
    )
    parser.add_argument(
        "--test_mode", default="ALL", type=str.upper, choices=["ALL", "GEN", "CC", "SC"],
        help="test setting to run: GEN, CC, SC or ALL (default: ALL)"
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    if cfg.DATASETS.NAMES in ['ltcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange']:
        train_loader_stage2_cc, train_loader_stage2_sc, train_loader_stage1, galleryloader, queryloader, num_query, num_classes,\
        camera_num, view_num, clt_num, pid2clothes, dataset = make_dataloader(cfg)
    elif cfg.DATASETS.NAMES=='prcc':
        train_loader_stage2_cc, train_loader_stage2_sc, train_loader_stage1, galleryloader, queryloader_same, queryloader_diff, num_query, num_classes, \
        camera_num, view_num, clt_num, galleryloader_general, pid2clothes, dataset = make_dataloader(cfg)
        queryloader = [queryloader_same, queryloader_diff]
    else:
        train_loader_stage2, train_loader_stage1, val_loader, num_query, num_classes, camera_num, view_num, clt_num = make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num = view_num, clothes_num=clt_num)

    device = "cuda"
    model.to(device)
    import torch
    import torch.nn as nn
    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for testing'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
            model.module.load_param(cfg.TEST.WEIGHT)
        else:
            model.load_param(cfg.TEST.WEIGHT)

    model.eval()
    test_modes = ["GEN", "CC", "SC"] if args.test_mode == "ALL" else [args.test_mode]
    if cfg.DATASETS.NAMES == 'prcc':
        queryloader_same, queryloader_diff = queryloader[0], queryloader[1]
        for mode in test_modes:
            print("Test {}".format(mode))
            if mode == 'GEN':
                rank1 = test_prcc(cfg, model, queryloader_same, queryloader_diff, galleryloader,
                                  galleryloader_general, task_input=mode)
            else:
                rank1 = test_prcc(cfg, model, queryloader_same, queryloader_diff, galleryloader, task_input=mode)
    else:
        for mode in test_modes:
            print("Test {}".format(mode))
            rank1 = test(cfg, model, queryloader, galleryloader, task_input=mode)

