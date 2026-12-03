import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset, ImageDataset_CC
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler, RandomIdentitySamplerCC
from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501
from .msmt17 import MSMT17
from .sampler_ddp import RandomIdentitySampler_DDP, RandomIdentitySamplerCC_DDP
import torch.distributed as dist
from .occ_duke import OCC_DukeMTMCreID
from .vehicleid import VehicleID
from .veri import VeRi
from .ltcc import LTCC
from .prcc import PRCC
from .vcclothes import VCClothes, VCClothesClothesChanging, VCClothesSameClothes
from .last import LaST
from .deepchange import DeepChange
from .reid5o import ReID5o
from PIL import Image
import random
import math
import numpy as np
from collections import deque

__factory = {
    'market1501': Market1501,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'occ_duke': OCC_DukeMTMCreID,
    'veri': VeRi,
    'VehicleID': VehicleID,
    'ltcc':LTCC,
    'prcc':PRCC,
    'vcclothes': VCClothes,
    'vcclothes_cc': VCClothesClothesChanging,
    'vcclothes_sc': VCClothesSameClothes,
    'last': LaST,
    'deepchange': DeepChange,
    'reid5o': ReID5o,
}

def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids , _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids,

def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths

def train_collate_fn_cc(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, clothes_ids, img_paths = zip(*batch) # [img_path, pid, camid, clothes_id]
    pids = torch.tensor(pids, dtype=torch.int64)
    clothes_ids = torch.tensor(clothes_ids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, clothes_ids, img_paths

def val_collate_fn_cc(batch):
    imgs, pids, camids, clothes_ids, _ = zip(*batch) # [img_path, pid, camid, clothes_id]
    pids = torch.tensor(pids, dtype=torch.int64)
    clothes_ids = torch.tensor(clothes_ids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, clothes_ids

class IterLoader:
    def __init__(self, loader, length=None):
        self.loader = loader
        self.length = length
        self.iter = None

    def __len__(self):
        if (self.length is not None):
            return self.length
        return len(self.loader)

    def new_epoch(self):
        self.iter = iter(self.loader)

    def next(self):
        try:
            return next(self.iter)
        except:
            self.iter = iter(self.loader)
            return next(self.iter)

class RandomPatch(object):
    """Random patch data augmentation.
    There is a patch pool that stores randomly extracted pathces from person images.
    For each input image, RandomPatch
        1) extracts a random patch and stores the patch in the patch pool;
        2) randomly selects a patch from the patch pool and pastes it on the
           input (at random position) to simulate occlusion.
    Reference:
        - Zhou et al. Omni-Scale Feature Learning for Person Re-Identification. ICCV, 2019.
        - Zhou et al. Learning Generalisable Omni-Scale Representations
          for Person Re-Identification. arXiv preprint, 2019.
    """

    def __init__(self, prob_happen=0.5, pool_capacity=50000, min_sample_size=100,
                 patch_min_area=0.01, patch_max_area=0.5, patch_min_ratio=0.1,
                 prob_rotate=0.5, prob_flip_leftright=0.5,
                 ):
        self.prob_happen = prob_happen

        self.patch_min_area = patch_min_area
        self.patch_max_area = patch_max_area
        self.patch_min_ratio = patch_min_ratio

        self.prob_rotate = prob_rotate
        self.prob_flip_leftright = prob_flip_leftright

        self.patchpool = deque(maxlen=pool_capacity)
        self.min_sample_size = min_sample_size

    def generate_wh(self, W, H):
        area = W * H
        for attempt in range(100):
            target_area = random.uniform(self.patch_min_area, self.patch_max_area) * area
            aspect_ratio = random.uniform(self.patch_min_ratio, 1. / self.patch_min_ratio)
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < W and h < H:
                return w, h
        return None, None

    def transform_patch(self, patch):
        if random.uniform(0, 1) > self.prob_flip_leftright:
            patch = patch.transpose(Image.FLIP_LEFT_RIGHT)
        if random.uniform(0, 1) > self.prob_rotate:
            patch = patch.rotate(random.randint(-10, 10))
        return patch

    def __call__(self, img):
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img.astype(np.uint8))

        W, H = img.size  # original image size

        # collect new patch
        w, h = self.generate_wh(W, H)
        if w is not None and h is not None:
            x1 = random.randint(0, W - w)
            y1 = random.randint(0, H - h)
            new_patch = img.crop((x1, y1, x1 + w, y1 + h))
            self.patchpool.append(new_patch)

        if len(self.patchpool) < self.min_sample_size:
            return img

        if random.uniform(0, 1) > self.prob_happen:
            return img

        # paste a randomly selected patch on a random position
        patch = random.sample(self.patchpool, 1)[0]
        patchW, patchH = patch.size
        x1 = random.randint(0, W - patchW)
        y1 = random.randint(0, H - patchH)
        patch = self.transform_patch(patch)
        img.paste(patch, (x1, y1))

        return img

def make_dataloader(cfg):
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            # RandomPatch(0.5),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            # T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.5),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
            # RandomErasing(probability=cfg.INPUT.RE_PROB, mean=cfg.INPUT.PIXEL_MEAN)
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)
    # dataset2 = __factory['market1501'](root='/opt/data/private/')
    if cfg.DATASETS.NAMES in ['ltcc', 'prcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
        # train_set = ImageDataset_CC(dataset2.train, val_transforms)
        train_set_normal = ImageDataset_CC(dataset.train, val_transforms)
        train_set_cc = ImageDataset_CC(dataset.train_cc, train_transforms)
        train_set_sc = ImageDataset_CC(dataset.train_sc, train_transforms)
        # train_set_t = ImageDataset_CC(dataset.gallery, train_transforms)
    else:
        train_set = ImageDataset(dataset.train, train_transforms)
        train_set_normal = ImageDataset(dataset.train, val_transforms)
    if cfg.DATASETS.NAMES in ['prcc']:
        num_classes = dataset.num_train_pids_cc
        clt_num = dataset.num_train_clothes_cc
    if cfg.DATASETS.NAMES in ['ltcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
        num_classes = dataset.num_train_pids
        clt_num = dataset.num_train_clothes
    if cfg.DATASETS.NAMES in ['ltcc', 'prcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
        # clt_num = dataset.num_train_clothes_cc
        # clt_num = dataset.num_train_clothes
        cam_num = dataset.num_train_cams
        view_num = 0
        pid2clothes = dataset.pid2clothes
    else:
        clt_num = 0
        cam_num = dataset.num_train_cams
        view_num = dataset.num_train_vids

    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            if cfg.DATASETS.NAMES in ['ltcc', 'prcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
                train_loader_stage2_cc = IterLoader(DataLoader(
                    train_set_cc, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                    sampler=RandomIdentitySamplerCC_DDP(dataset.train_sc, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                                                  cfg.DATALOADER.NUM_INSTANCE, num_per_clothes=4),
                    num_workers=num_workers, collate_fn=train_collate_fn_cc
                ), length=200)

                train_loader_stage2_sc = IterLoader(DataLoader(
                    train_set_sc, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                    sampler=RandomIdentitySampler_DDP(dataset.train_sc, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                                                  cfg.DATALOADER.NUM_INSTANCE),
                    num_workers=num_workers, collate_fn=train_collate_fn_cc
                ), length=200)
                # pass
            else:
                mini_batch_size = cfg.SOLVER.STAGE2.IMS_PER_BATCH // dist.get_world_size()
                data_sampler = RandomIdentitySampler_DDP(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                                                         cfg.DATALOADER.NUM_INSTANCE)
                batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
                train_loader_stage2 = torch.utils.data.DataLoader(
                    train_set,
                    num_workers=num_workers,
                    batch_sampler=batch_sampler,
                    collate_fn=train_collate_fn,
                    pin_memory=True,
                )
        else:
            if cfg.DATASETS.NAMES in ['ltcc', 'prcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
                # train_loader_stage2 = DataLoader(
                #     train_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #     sampler=RandomIdentitySamplerCC(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #                                   cfg.DATALOADER.NUM_INSTANCE, num_per_clothes=4),
                #     num_workers=num_workers, collate_fn=train_collate_fn_cc
                # )
                train_loader_stage2_cc = IterLoader(DataLoader(
                    train_set_cc, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                    sampler=RandomIdentitySamplerCC(dataset.train_cc, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                                                  cfg.DATALOADER.NUM_INSTANCE, num_per_clothes=1), #2, 1
                    num_workers=num_workers, collate_fn=train_collate_fn_cc
                ), length=200)

                # train_loader_stage2_cc = IterLoader(DataLoader(
                #     train_set_cc, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #     sampler=RandomIdentitySamplerCC(dataset.train_cc, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #                                   cfg.DATALOADER.NUM_INSTANCE, num_per_clothes=2), # 4
                #     num_workers=num_workers, collate_fn=train_collate_fn_cc
                # ), length=200)

                # train_loader_stage2_cc = IterLoader(DataLoader(
                #     train_set_t, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #     sampler=RandomIdentitySamplerCC(dataset.gallery, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #                                   cfg.DATALOADER.NUM_INSTANCE, num_per_clothes=4), # 4
                #     num_workers=num_workers, collate_fn=train_collate_fn_cc
                # ), length=200)

                # train_loader_stage2_cc = IterLoader(DataLoader(
                #     train_set_cc, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #     sampler=RandomIdentitySampler(dataset.train_sc, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #                                   cfg.DATALOADER.NUM_INSTANCE), # 4
                #     num_workers=num_workers, collate_fn=train_collate_fn_cc
                # ), length=200)

                train_loader_stage2_sc = IterLoader(DataLoader(
                    train_set_sc, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                    sampler=RandomIdentitySampler(dataset.train_sc, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                                                  cfg.DATALOADER.NUM_INSTANCE),
                    num_workers=num_workers, collate_fn=train_collate_fn_cc
                ), length=200)
                # train_loader_stage2_sc = DataLoader(
                #     train_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #     sampler=RandomIdentitySampler(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                #                                   cfg.DATALOADER.NUM_INSTANCE),
                #     num_workers=num_workers, collate_fn=train_collate_fn_cc
                # )
            else:
                train_loader_stage2 = DataLoader(
                    train_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                    sampler=RandomIdentitySampler(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),
                    num_workers=num_workers, collate_fn=train_collate_fn
                )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader_stage2 = DataLoader(
            train_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=train_collate_fn)
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    # train_loader_stage1 = DataLoader(train_set_normal, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
    #     collate_fn=train_collate_fn)

    if cfg.DATASETS.NAMES in ['ltcc', 'prcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
        # train_loader_stage1 = DataLoader(train_set_cc, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=True,
        #                                  num_workers=num_workers,
        #                                  collate_fn=train_collate_fn_cc) # NO sample strategy apply
        train_loader_stage1 = DataLoader(train_set_normal, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=False,
                                         num_workers=num_workers,
                                         collate_fn=train_collate_fn_cc) # NO sample strategy apply
        # train_loader_stage1 = DataLoader(train_set, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=False,
        #                                  num_workers=num_workers,
        #                                  collate_fn=train_collate_fn_cc) # NO sample strategy apply

        # train_loader_stage1_sc = IterLoader(DataLoader(train_set_sc, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=True,
        #                                  num_workers=num_workers,
        #                                  collate_fn=train_collate_fn_cc), length=200)
        # train_loader_stage1_cc = IterLoader(DataLoader(train_set_cc, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=True,
        #                                  num_workers=num_workers,
        #                                  collate_fn=train_collate_fn_cc), length=200)
        # train_loader_stage1 = [train_loader_stage1_sc, train_loader_stage1_cc, train_loader_stage1]

        gallery_set = ImageDataset_CC(dataset.gallery, val_transforms)
        galleryloader = DataLoader(gallery_set,  batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
                collate_fn=val_collate_fn_cc)

        if cfg.DATASETS.NAMES in ['ltcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
            query_set = ImageDataset_CC(dataset.query, val_transforms)
            queryloader = DataLoader(query_set,  batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
                                            collate_fn=val_collate_fn_cc)
            return train_loader_stage2_cc, train_loader_stage2_sc, train_loader_stage1, galleryloader, queryloader, len(
                dataset.query),  num_classes, cam_num, view_num, clt_num, pid2clothes, dataset
        else:
            queryloader_same_set = ImageDataset_CC(dataset.query_same, val_transforms)
            queryloader_diff_set = ImageDataset_CC(dataset.query_diff, val_transforms)
            queryloader_same = DataLoader(queryloader_same_set,  batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
                                            collate_fn=val_collate_fn_cc)
            queryloader_diff = DataLoader(queryloader_diff_set,  batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
                                            collate_fn=val_collate_fn_cc)

            gallery_general_set = ImageDataset_CC(dataset.gallery_general, val_transforms)
            galleryloader_general = DataLoader(gallery_general_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False,
                                       num_workers=num_workers,
                                       collate_fn=val_collate_fn_cc)

            return train_loader_stage2_cc, train_loader_stage2_sc, train_loader_stage1, galleryloader, queryloader_same, queryloader_diff, \
                   len(dataset.query_same)+len(dataset.query_diff), num_classes, cam_num, view_num, clt_num, galleryloader_general, pid2clothes, dataset
            # return train_loader_stage2, train_loader_stage1, galleryloader, queryloader_same, queryloader_diff, \
            #        len(dataset.query_same)+len(dataset.query_diff), num_classes, cam_num, view_num, clt_num

    else:
        train_loader_stage1 = DataLoader(train_set_normal, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=True,
                                         num_workers=num_workers,
                                         collate_fn=train_collate_fn)

        val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)

        val_loader = DataLoader(val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
            collate_fn=val_collate_fn)
        # val_loader = DataLoader(val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        #     collate_fn=train_collate_fn)

        return train_loader_stage2, train_loader_stage1, val_loader, len(dataset.query), num_classes, cam_num, view_num
