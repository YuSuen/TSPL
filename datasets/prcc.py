import collections
import os
import re
import glob
import random
import math
import logging
import numpy as np
import os.path as osp
from scipy.io import loadmat

class PRCC(object):
    """ PRCC

    Reference:
        Yang et al. Person Re-identification by Contour Sketch under Moderate Clothing Change. TPAMI, 2019.

    URL: https://drive.google.com/file/d/1yTYawRm4ap3M-j0PjLQJ--xmZHseFDLz/view
    """
    dataset_dir = 'prcc'

    def __init__(self, root='data', **kwargs):
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'rgb/train')
        self.val_dir = osp.join(self.dataset_dir, 'rgb/val')
        self.test_dir = osp.join(self.dataset_dir, 'rgb/test')
        self._check_before_run()

        # dataset_cc, dataset_sc, num_pids, num_imgs_cc, num_imgs_sc, num_clothes, pid2clothes

        train, train_cc, train_sc, num_train_pids_cc, num_train_pids_sc,num_train_imgs_cc, num_train_imgs_sc, num_train_clothes_cc, \
        num_train_clothes_sc, pid2clothes, num_train_cams = self._process_dir_train(self.train_dir)
        val, val_cc, val_sc, num_val_pids_cc, num_val_pids_sc, num_val_imgs_cc, num_val_imgs_sc, num_val_clothes_cc, num_val_clothes_sc, _, _= \
            self._process_dir_train(self.val_dir)

        query_same, query_diff, gallery, num_test_pids, \
        num_query_imgs_same, num_query_imgs_diff, num_gallery_imgs, \
        num_test_clothes, gallery_idx, num_test_cams, gallery_general = self._process_dir_test(self.test_dir)

        num_total_pids = num_train_pids_cc + num_train_pids_sc + num_test_pids
        num_test_imgs = num_query_imgs_same + num_query_imgs_diff + num_gallery_imgs
        num_total_imgs = num_train_imgs_cc + num_train_imgs_sc + num_val_imgs_cc + num_val_imgs_sc + num_test_imgs
        num_total_clothes = num_train_clothes_cc + num_test_clothes

        logger = logging.getLogger('transreid.dataset')
        logger.info("=> PRCC loaded")
        logger.info("Dataset statistics:")
        logger.info("  --------------------------------------------")
        logger.info("  subset      | # ids | # images | # clothes")
        logger.info("  --------------------------------------------")
        logger.info("  train_cc    | {:5d} | {:8d} | {:9d}".format(num_train_pids_cc, num_train_imgs_cc, num_train_clothes_cc))
        logger.info("  train_sc    | {:5d} | {:8d} | {:9d}".format(num_train_pids_sc, num_train_imgs_sc, num_train_clothes_sc))
        logger.info("  val_cc      | {:5d} | {:8d} | {:9d}".format(num_val_pids_cc, num_val_imgs_cc, num_val_clothes_cc))
        logger.info("  val_sc      | {:5d} | {:8d} | {:9d}".format(num_val_pids_sc, num_val_imgs_sc, num_val_clothes_sc))
        logger.info("  test        | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_test_clothes))
        logger.info("  query(same) | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs_same))
        logger.info("  query(diff) | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs_diff))
        logger.info("  gallery     | {:5d} | {:8d} |".format(num_test_pids, num_gallery_imgs))
        logger.info("  --------------------------------------------")
        logger.info("  total       | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
        logger.info("  --------------------------------------------")

        self.train = train
        self.train_cc = train_cc
        self.train_sc = train_sc
        self.val_cc = val_cc
        self.val_sc = val_sc
        self.query_same = query_same
        self.query_diff = query_diff
        self.gallery = gallery
        self.gallery_general = gallery_general

        self.num_train_pids_cc = num_train_pids_cc
        self.num_train_pids_sc = num_train_pids_sc
        self.num_train_clothes_cc = num_train_clothes_cc
        self.num_train_clothes_sc = num_train_clothes_sc
        self.pid2clothes = pid2clothes
        self.gallery_idx = gallery_idx
        self.num_train_cams = num_train_cams
        self.num_test_cams = num_test_cams


    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.val_dir):
            raise RuntimeError("'{}' is not available".format(self.val_dir))
        if not osp.exists(self.test_dir):
            raise RuntimeError("'{}' is not available".format(self.test_dir))

    def _process_dir_train(self, dir_path):
        pdirs = glob.glob(osp.join(dir_path, '*'))
        pdirs.sort()
        # all###########################################################################################################
        pid_container = set()
        clothes_container = set()
        for pdir in pdirs:
            pid = int(osp.basename(pdir))
            pid_container.add(pid)
            img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
            for img_dir in img_dirs:
                cam = osp.basename(img_dir)[0] # 'A' or 'B' or 'C'
                if cam in ['A', 'B']:
                    clothes_container.add(osp.basename(pdir))
                else:
                    clothes_container.add(osp.basename(pdir)+osp.basename(img_dir)[0])
        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid:label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes_id:label for label, clothes_id in enumerate(clothes_container)}
        cam2label = {'A': 0, 'B': 1, 'C': 2}
        num_cams = len(cam2label)
        num_pids = len(pid_container)
        num_clothes = len(clothes_container)

        dataset = []
        pid2clothes = np.zeros((num_pids, num_clothes))
        for pdir in pdirs:
            pid = int(osp.basename(pdir))
            img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
            for img_dir in img_dirs:
                cam = osp.basename(img_dir)[0] # 'A' or 'B' or 'C'
                label = pid2label[pid]
                camid = cam2label[cam]
                if cam in ['A', 'B']:
                    clothes_id = clothes2label[osp.basename(pdir)]
                else:
                    clothes_id = clothes2label[osp.basename(pdir)+osp.basename(img_dir)[0]]
                dataset.append((img_dir, label, camid, clothes_id))
                pid2clothes[label, clothes_id] = 1

        #cc#############################################################################################################
        # pid_container = set()
        # clothes_container = set()
        # for pdir in pdirs:
        #     pid = int(osp.basename(pdir))
        #     pid_container.add(pid)
        #     img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
        #     for img_dir in img_dirs:
        #         cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
        #         if cam in ['A']:
        #             clothes_container.add(osp.basename(pdir))
        #         elif cam in ['C']:
        #             # continue
        #             clothes_container.add(osp.basename(pdir) + osp.basename(img_dir)[0])
        #         else:
        #             continue
        # pid_container = sorted(pid_container)
        # clothes_container = sorted(clothes_container)
        # pid2label = {pid: label for label, pid in enumerate(pid_container)}
        # clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}
        # cam2label = {'A': 0, 'B': 1, 'C': 2}
        #
        # num_pids_cc = len(pid_container)
        # num_clothes_cc = len(clothes_container)
        # num_cams = len(cam2label)

        dataset_cc = []
        pids_cc = []
        cids_cc = []
        # pid2clothes = np.zeros((num_pids_cc, num_clothes_cc))
        for pdir in pdirs:
            pid = int(osp.basename(pdir))
            img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
            for img_dir in img_dirs:
                cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
                label = pid2label[pid]
                camid = cam2label[cam]
                if cam in ['A']:
                    clothes_id = clothes2label[osp.basename(pdir)]
                elif cam in ['C']:
                    # continue
                    clothes_id = clothes2label[osp.basename(pdir) + osp.basename(img_dir)[0]]
                else:
                    continue
                dataset_cc.append((img_dir, label, camid, clothes_id))
                # pid2clothes[label, clothes_id] = 1
                pids_cc.append(label)
                cids_cc.append(clothes_id)

        num_imgs_cc = len(dataset_cc)
        num_pids_cc = len(set(pids_cc))
        num_clothes_cc = len(set(cids_cc))
        #sc#############################################################################################################
        # pid_container = set()
        # clothes_container = set()
        # for pdir in pdirs:
        #     pid = int(osp.basename(pdir))
        #     pid_container.add(pid)
        #     img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
        #     for img_dir in img_dirs:
        #         cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
        #         if cam in ['A', 'B']:
        #             clothes_container.add(osp.basename(pdir))
        #         else:
        #             continue
        # pid_container = sorted(pid_container)
        # clothes_container = sorted(clothes_container)
        # pid2label = {pid: label for label, pid in enumerate(pid_container)}
        # clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}
        # cam2label = {'A': 0, 'B': 1, 'C': 2}
        #
        # num_pids_sc = len(pid_container)
        # num_clothes_sc = len(clothes_container)
        # num_cams_sc = len(cam2label)

        dataset_sc = []
        pids_sc = []
        cids_sc = []
        # pid2clothes = np.zeros((num_pids_sc, num_clothes_sc))
        for pdir in pdirs:
            pid = int(osp.basename(pdir))
            img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
            for img_dir in img_dirs:
                cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
                label = pid2label[pid]
                camid = cam2label[cam]
                if cam in ['A', 'B']:
                    clothes_id = clothes2label[osp.basename(pdir)]
                else:
                    continue
                dataset_sc.append((img_dir, label, camid, clothes_id))
                pids_sc.append(label)
                cids_sc.append(clothes_id)
                # pid2clothes[label, clothes_id] = 1

        num_imgs_sc = len(dataset_sc)
        num_pids_sc = len(set(pids_sc))
        num_clothes_sc = len(set(cids_sc))
        return dataset, dataset_cc, dataset_sc, num_pids_cc, num_pids_sc, num_imgs_cc, num_imgs_sc, num_clothes_cc, num_clothes_sc, pid2clothes, num_cams

    def _process_dir_test(self, test_path):
        pdirs = glob.glob(osp.join(test_path, '*'))
        pdirs.sort()

        pid_container = set()
        for pdir in glob.glob(osp.join(test_path, 'A', '*')):
            pid = int(osp.basename(pdir))
            pid_container.add(pid)
        pid_container = sorted(pid_container)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        cam2label = {'A': 0, 'B': 1, 'C': 2}

        num_pids = len(pid_container)
        num_clothes = num_pids * 2
        num_cams = len(cam2label)

        query_dataset_same_clothes = []
        query_dataset_diff_clothes = []
        gallery_dataset = []

        query_sc = collections.defaultdict(list)
        query_cc = collections.defaultdict(list)
        gallery_dataset_general = list()

        for cam in ['A', 'B', 'C']:
            pdirs = glob.glob(osp.join(test_path, cam, '*'))
            for pdir in pdirs:
                pid = int(osp.basename(pdir))
                img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
                for img_dir in img_dirs:
                    # pid = pid2label[pid]
                    camid = cam2label[cam]
                    if cam == 'A':
                        clothes_id = pid2label[pid] * 2
                        gallery_dataset.append((img_dir, pid, camid, clothes_id))
                    elif cam == 'B':
                        clothes_id = pid2label[pid] * 2
                        query_dataset_same_clothes.append((img_dir, pid, camid, clothes_id))
                        # query_sc[pid].append((img_dir, pid, camid, clothes_id))  # add siu
                        gallery_dataset_general.append((img_dir, pid, camid, clothes_id))
                    else:
                        clothes_id = pid2label[pid] * 2 + 1
                        query_dataset_diff_clothes.append((img_dir, pid, camid, clothes_id))
                        # query_cc[pid].append((img_dir, pid, camid, clothes_id))  # add siu
                        gallery_dataset_general.append((img_dir, pid, camid, clothes_id))

        # qs 与 qd 各取一半作为general场景的gallery， 原始的gallery作为query
        # for id_info in query_cc:
        #     random.seed(3)
        #     max_index = int(len(query_cc[id_info])//2)
        #     gallery_data = random.sample(query_cc[id_info], max_index)
        #     gallery_dataset_general.extend(gallery_data)
        #
        # for id_info in query_sc:
        #     random.seed(3)
        #     max_index = int(len(query_sc[id_info])//2)
        #     gallery_data = random.sample(query_sc[id_info], max_index)
        #     gallery_dataset_general.extend(gallery_data)

        pid2imgidx = {}
        for idx, (img_dir, pid, camid, clothes_id) in enumerate(gallery_dataset):
            if pid not in pid2imgidx:
                pid2imgidx[pid] = []
            pid2imgidx[pid].append(idx)

        # get 10 gallery index to perform single-shot test
        gallery_idx = {}
        random.seed(3)
        for idx in range(0, 10):
            gallery_idx[idx] = []
            for pid in pid2imgidx:
                gallery_idx[idx].append(random.choice(pid2imgidx[pid]))

        num_imgs_query_same = len(query_dataset_same_clothes)
        num_imgs_query_diff = len(query_dataset_diff_clothes)
        num_imgs_gallery = len(gallery_dataset)

        return query_dataset_same_clothes, query_dataset_diff_clothes, gallery_dataset, \
               num_pids, num_imgs_query_same, num_imgs_query_diff, num_imgs_gallery, \
               num_clothes, gallery_idx, num_cams, gallery_dataset_general

# class PRCC(object):
#     """ PRCC
#
#     Reference:
#         Yang et al. Person Re-identification by Contour Sketch under Moderate Clothing Change. TPAMI, 2019.
#
#     URL: https://drive.google.com/file/d/1yTYawRm4ap3M-j0PjLQJ--xmZHseFDLz/view
#     """
#     dataset_dir = 'prcc'
#
#     def __init__(self, root='data', **kwargs):
#         self.dataset_dir = osp.join(root, self.dataset_dir)
#         self.train_dir = osp.join(self.dataset_dir, 'rgb/train')
#         self.val_dir = osp.join(self.dataset_dir, 'rgb/val')
#         self.test_dir = osp.join(self.dataset_dir, 'rgb/test')
#         self._check_before_run()
#
#         # dataset_cc, dataset_sc, num_pids, num_imgs_cc, num_imgs_sc, num_clothes, pid2clothes
#
#         train_cc, train_sc, num_train_pids_cc, num_train_pids_sc,num_train_imgs_cc, num_train_imgs_sc, num_train_clothes_cc, \
#         num_train_clothes_sc, pid2clothes, num_train_cams = self._process_dir_train(self.train_dir)
#         val_cc, val_sc, num_val_pids_cc, num_val_pids_sc, num_val_imgs_cc, num_val_imgs_sc, num_val_clothes_cc, num_val_clothes_sc, _, _= \
#             self._process_dir_train(self.val_dir)
#
#         query_same, query_diff, gallery, num_test_pids, \
#         num_query_imgs_same, num_query_imgs_diff, num_gallery_imgs, \
#         num_test_clothes, gallery_idx, num_test_cams, gallery_general = self._process_dir_test(self.test_dir)
#
#         num_total_pids = num_train_pids_cc + num_train_pids_sc + num_test_pids
#         num_test_imgs = num_query_imgs_same + num_query_imgs_diff + num_gallery_imgs
#         num_total_imgs = num_train_imgs_cc + num_train_imgs_sc + num_val_imgs_cc + num_val_imgs_sc + num_test_imgs
#         num_total_clothes = num_train_clothes_cc + num_test_clothes
#
#         logger = logging.getLogger('transreid.dataset')
#         logger.info("=> PRCC loaded")
#         logger.info("Dataset statistics:")
#         logger.info("  --------------------------------------------")
#         logger.info("  subset      | # ids | # images | # clothes")
#         logger.info("  --------------------------------------------")
#         logger.info("  train_cc    | {:5d} | {:8d} | {:9d}".format(num_train_pids_cc, num_train_imgs_cc, num_train_clothes_cc))
#         logger.info("  train_sc    | {:5d} | {:8d} | {:9d}".format(num_train_pids_sc, num_train_imgs_sc, num_train_clothes_sc))
#         logger.info("  val_cc      | {:5d} | {:8d} | {:9d}".format(num_val_pids_cc, num_val_imgs_cc, num_val_clothes_cc))
#         logger.info("  val_sc      | {:5d} | {:8d} | {:9d}".format(num_val_pids_sc, num_val_imgs_sc, num_val_clothes_sc))
#         logger.info("  test        | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_test_clothes))
#         logger.info("  query(same) | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs_same))
#         logger.info("  query(diff) | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs_diff))
#         logger.info("  gallery     | {:5d} | {:8d} |".format(num_test_pids, num_gallery_imgs))
#         logger.info("  --------------------------------------------")
#         logger.info("  total       | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
#         logger.info("  --------------------------------------------")
#
#         self.train_cc = train_cc
#         self.train_sc = train_sc
#         self.val_cc = val_cc
#         self.val_sc = val_sc
#         self.query_same = query_same
#         self.query_diff = query_diff
#         self.gallery = gallery
#         self.gallery_general = gallery_general
#
#         self.num_train_pids_cc = num_train_pids_cc
#         self.num_train_pids_sc = num_train_pids_sc
#         self.num_train_clothes_cc = num_train_clothes_cc
#         self.num_train_clothes_sc = num_train_clothes_sc
#         self.pid2clothes = pid2clothes
#         self.gallery_idx = gallery_idx
#         self.num_train_cams = num_train_cams
#         self.num_test_cams = num_test_cams
#
#
#     def _check_before_run(self):
#         """Check if all files are available before going deeper"""
#         if not osp.exists(self.dataset_dir):
#             raise RuntimeError("'{}' is not available".format(self.dataset_dir))
#         if not osp.exists(self.train_dir):
#             raise RuntimeError("'{}' is not available".format(self.train_dir))
#         if not osp.exists(self.val_dir):
#             raise RuntimeError("'{}' is not available".format(self.val_dir))
#         if not osp.exists(self.test_dir):
#             raise RuntimeError("'{}' is not available".format(self.test_dir))
#
#     def _process_dir_train(self, dir_path):
#         pdirs = glob.glob(osp.join(dir_path, '*'))
#         pdirs.sort()
#         # all###########################################################################################################
#         pid_container = set()
#         clothes_container = set()
#         for pdir in pdirs:
#             pid = int(osp.basename(pdir))
#             pid_container.add(pid)
#             img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#             for img_dir in img_dirs:
#                 cam = osp.basename(img_dir)[0] # 'A' or 'B' or 'C'
#                 if cam in ['A', 'B']:
#                     clothes_container.add(osp.basename(pdir))
#                 else:
#                     clothes_container.add(osp.basename(pdir)+osp.basename(img_dir)[0])
#         pid_container = sorted(pid_container)
#         clothes_container = sorted(clothes_container)
#         pid2label = {pid:label for label, pid in enumerate(pid_container)}
#         clothes2label = {clothes_id:label for label, clothes_id in enumerate(clothes_container)}
#         cam2label = {'A': 0, 'B': 1, 'C': 2}
#         num_cams = len(cam2label)
#         num_pids = len(pid_container)
#         num_clothes = len(clothes_container)
#
#         dataset = []
#         pid2clothes = np.zeros((num_pids, num_clothes))
#         for pdir in pdirs:
#             pid = int(osp.basename(pdir))
#             img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#             for img_dir in img_dirs:
#                 cam = osp.basename(img_dir)[0] # 'A' or 'B' or 'C'
#                 label = pid2label[pid]
#                 camid = cam2label[cam]
#                 if cam in ['A', 'B']:
#                     clothes_id = clothes2label[osp.basename(pdir)]
#                 else:
#                     clothes_id = clothes2label[osp.basename(pdir)+osp.basename(img_dir)[0]]
#                 dataset.append((img_dir, label, camid, clothes_id))
#                 pid2clothes[label, clothes_id] = 1
#
#         #cc#############################################################################################################
#         # pid_container = set()
#         # clothes_container = set()
#         # for pdir in pdirs:
#         #     pid = int(osp.basename(pdir))
#         #     pid_container.add(pid)
#         #     img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#         #     for img_dir in img_dirs:
#         #         cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
#         #         if cam in ['A']:
#         #             clothes_container.add(osp.basename(pdir))
#         #         elif cam in ['C']:
#         #             # continue
#         #             clothes_container.add(osp.basename(pdir) + osp.basename(img_dir)[0])
#         #         else:
#         #             continue
#         # pid_container = sorted(pid_container)
#         # clothes_container = sorted(clothes_container)
#         # pid2label = {pid: label for label, pid in enumerate(pid_container)}
#         # clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}
#         # cam2label = {'A': 0, 'B': 1, 'C': 2}
#         #
#         # num_pids_cc = len(pid_container)
#         # num_clothes_cc = len(clothes_container)
#         # num_cams = len(cam2label)
#
#         dataset_cc = []
#         # pid2clothes = np.zeros((num_pids_cc, num_clothes_cc))
#         for pdir in pdirs:
#             pid = int(osp.basename(pdir))
#             img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#             for img_dir in img_dirs:
#                 cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
#                 label = pid2label[pid]
#                 camid = cam2label[cam]
#                 if cam in ['A']:
#                     clothes_id = clothes2label[osp.basename(pdir)]
#                 elif cam in ['C']:
#                     # continue
#                     clothes_id = clothes2label[osp.basename(pdir) + osp.basename(img_dir)[0]]
#                 else:
#                     continue
#                 dataset_cc.append((img_dir, label, camid, clothes_id))
#                 # pid2clothes[label, clothes_id] = 1
#
#         num_imgs_cc = len(dataset_cc)
#
#         #sc#############################################################################################################
#         # pid_container = set()
#         # clothes_container = set()
#         # for pdir in pdirs:
#         #     pid = int(osp.basename(pdir))
#         #     pid_container.add(pid)
#         #     img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#         #     for img_dir in img_dirs:
#         #         cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
#         #         if cam in ['A', 'B']:
#         #             clothes_container.add(osp.basename(pdir))
#         #         else:
#         #             continue
#         # pid_container = sorted(pid_container)
#         # clothes_container = sorted(clothes_container)
#         # pid2label = {pid: label for label, pid in enumerate(pid_container)}
#         # clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}
#         # cam2label = {'A': 0, 'B': 1, 'C': 2}
#         #
#         # num_pids_sc = len(pid_container)
#         # num_clothes_sc = len(clothes_container)
#         # num_cams_sc = len(cam2label)
#
#         dataset_sc = []
#         # pid2clothes = np.zeros((num_pids_sc, num_clothes_sc))
#         for pdir in pdirs:
#             pid = int(osp.basename(pdir))
#             img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#             for img_dir in img_dirs:
#                 cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
#                 label = pid2label[pid]
#                 camid = cam2label[cam]
#                 if cam in ['A', 'B']:
#                     clothes_id = clothes2label[osp.basename(pdir)]
#                 else:
#                     continue
#                 dataset_sc.append((img_dir, label, camid, clothes_id))
#                 # pid2clothes[label, clothes_id] = 1
#
#         num_imgs_sc = len(dataset_sc)
#
#         return dataset_cc, dataset_sc, num_pids_cc, num_pids_sc, num_imgs_cc, num_imgs_sc, num_clothes_cc, num_clothes_sc, pid2clothes, num_cams
#
#     def _process_dir_test(self, test_path):
#         pdirs = glob.glob(osp.join(test_path, '*'))
#         pdirs.sort()
#
#         pid_container = set()
#         for pdir in glob.glob(osp.join(test_path, 'A', '*')):
#             pid = int(osp.basename(pdir))
#             pid_container.add(pid)
#         pid_container = sorted(pid_container)
#         pid2label = {pid: label for label, pid in enumerate(pid_container)}
#         cam2label = {'A': 0, 'B': 1, 'C': 2}
#
#         num_pids = len(pid_container)
#         num_clothes = num_pids * 2
#         num_cams = len(cam2label)
#
#         query_dataset_same_clothes = []
#         query_dataset_diff_clothes = []
#         gallery_dataset = []
#
#         query_sc = collections.defaultdict(list)
#         query_cc = collections.defaultdict(list)
#         gallery_dataset_general = list()
#
#         for cam in ['A', 'B', 'C']:
#             pdirs = glob.glob(osp.join(test_path, cam, '*'))
#             for pdir in pdirs:
#                 pid = int(osp.basename(pdir))
#                 img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#                 for img_dir in img_dirs:
#                     # pid = pid2label[pid]
#                     camid = cam2label[cam]
#                     if cam == 'A':
#                         clothes_id = pid2label[pid] * 2
#                         gallery_dataset.append((img_dir, pid, camid, clothes_id))
#                     elif cam == 'B':
#                         clothes_id = pid2label[pid] * 2
#                         query_dataset_same_clothes.append((img_dir, pid, camid, clothes_id))
#                         query_sc[pid].append((img_dir, pid, camid, clothes_id))  # add siu
#                     else:
#                         clothes_id = pid2label[pid] * 2 + 1
#                         query_dataset_diff_clothes.append((img_dir, pid, camid, clothes_id))
#                         query_cc[pid].append((img_dir, pid, camid, clothes_id))  # add siu
#
#         # qs 与 qd 各取一半作为general场景的gallery， 原始的gallery作为query
#         for id_info in query_cc:
#             random.seed(3)
#             max_index = int(len(query_cc[id_info])//2)
#             gallery_data = random.sample(query_cc[id_info], max_index)
#             gallery_dataset_general.extend(gallery_data)
#
#         for id_info in query_sc:
#             random.seed(3)
#             max_index = int(len(query_sc[id_info])//2)
#             gallery_data = random.sample(query_sc[id_info], max_index)
#             gallery_dataset_general.extend(gallery_data)
#
#         pid2imgidx = {}
#         for idx, (img_dir, pid, camid, clothes_id) in enumerate(gallery_dataset):
#             if pid not in pid2imgidx:
#                 pid2imgidx[pid] = []
#             pid2imgidx[pid].append(idx)
#
#         # get 10 gallery index to perform single-shot test
#         gallery_idx = {}
#         random.seed(3)
#         for idx in range(0, 10):
#             gallery_idx[idx] = []
#             for pid in pid2imgidx:
#                 gallery_idx[idx].append(random.choice(pid2imgidx[pid]))
#
#         num_imgs_query_same = len(query_dataset_same_clothes)
#         num_imgs_query_diff = len(query_dataset_diff_clothes)
#         num_imgs_gallery = len(gallery_dataset)
#
#         return query_dataset_same_clothes, query_dataset_diff_clothes, gallery_dataset, \
#                num_pids, num_imgs_query_same, num_imgs_query_diff, num_imgs_gallery, \
#                num_clothes, gallery_idx, num_cams, gallery_dataset_general

# class PRCC(object):
#     """ PRCC
#
#     Reference:
#         Yang et al. Person Re-identification by Contour Sketch under Moderate Clothing Change. TPAMI, 2019.
#
#     URL: https://drive.google.com/file/d/1yTYawRm4ap3M-j0PjLQJ--xmZHseFDLz/view
#     """
#     dataset_dir = 'prcc'
#
#     def __init__(self, root='data', **kwargs):
#         self.dataset_dir = osp.join(root, self.dataset_dir)
#         self.train_dir = osp.join(self.dataset_dir, 'rgb/train')
#         self.val_dir = osp.join(self.dataset_dir, 'rgb/val')
#         self.test_dir = osp.join(self.dataset_dir, 'rgb/test')
#         self._check_before_run()
#
#         train, num_train_pids, num_train_imgs, num_train_clothes, pid2clothes = \
#             self._process_dir_train(self.train_dir)
#         val, num_val_pids, num_val_imgs, num_val_clothes, _ = \
#             self._process_dir_train(self.val_dir)
#
#         query_same, query_diff, gallery, num_test_pids, \
#         num_query_imgs_same, num_query_imgs_diff, num_gallery_imgs, \
#         num_test_clothes, gallery_idx = self._process_dir_test(self.test_dir)
#
#         num_total_pids = num_train_pids + num_test_pids
#         num_test_imgs = num_query_imgs_same + num_query_imgs_diff + num_gallery_imgs
#         num_total_imgs = num_train_imgs + num_val_imgs + num_test_imgs
#         num_total_clothes = num_train_clothes + num_test_clothes
#
#         logger = logging.getLogger('transreid.dataset')
#         logger.info("=> PRCC loaded")
#         logger.info("Dataset statistics:")
#         logger.info("  --------------------------------------------")
#         logger.info("  subset      | # ids | # images | # clothes")
#         logger.info("  --------------------------------------------")
#         logger.info("  train       | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_clothes))
#         logger.info("  val         | {:5d} | {:8d} | {:9d}".format(num_val_pids, num_val_imgs, num_val_clothes))
#         logger.info("  test        | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_test_clothes))
#         logger.info("  query(same) | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs_same))
#         logger.info("  query(diff) | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs_diff))
#         logger.info("  gallery     | {:5d} | {:8d} |".format(num_test_pids, num_gallery_imgs))
#         logger.info("  --------------------------------------------")
#         logger.info("  total       | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
#         logger.info("  --------------------------------------------")
#
#         self.train = train
#         self.val = val
#         self.query_same = query_same
#         self.query_diff = query_diff
#         self.gallery = gallery
#
#         self.num_train_pids = num_train_pids
#         self.num_train_clothes = num_train_clothes
#         self.pid2clothes = pid2clothes
#         self.gallery_idx = gallery_idx
#
#     def _check_before_run(self):
#         """Check if all files are available before going deeper"""
#         if not osp.exists(self.dataset_dir):
#             raise RuntimeError("'{}' is not available".format(self.dataset_dir))
#         if not osp.exists(self.train_dir):
#             raise RuntimeError("'{}' is not available".format(self.train_dir))
#         if not osp.exists(self.val_dir):
#             raise RuntimeError("'{}' is not available".format(self.val_dir))
#         if not osp.exists(self.test_dir):
#             raise RuntimeError("'{}' is not available".format(self.test_dir))
#
#     def _process_dir_train(self, dir_path):
#         pdirs = glob.glob(osp.join(dir_path, '*'))
#         pdirs.sort()
#
#         pid_container = set()
#         clothes_container = set()
#         for pdir in pdirs:
#             pid = int(osp.basename(pdir))
#             pid_container.add(pid)
#             img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#             for img_dir in img_dirs:
#                 cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
#                 # if cam in ['A', 'B']:
#                 #     clothes_container.add(osp.basename(pdir))
#                 # else:
#                 #     clothes_container.add(osp.basename(pdir) + osp.basename(img_dir)[0])
#                 if cam in ['A']:
#                     clothes_container.add(osp.basename(pdir))
#                 elif cam in ['C']:
#                     clothes_container.add(osp.basename(pdir) + osp.basename(img_dir)[0])
#                 else: continue
#         pid_container = sorted(pid_container)
#         clothes_container = sorted(clothes_container)
#         pid2label = {pid: label for label, pid in enumerate(pid_container)}
#         clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}
#         cam2label = {'A': 0, 'B': 1, 'C': 2}
#
#         num_pids = len(pid_container)
#         num_clothes = len(clothes_container)
#
#         dataset = []
#         pid2clothes = np.zeros((num_pids, num_clothes))
#         for pdir in pdirs:
#             pid = int(osp.basename(pdir))
#             img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#             for img_dir in img_dirs:
#                 cam = osp.basename(img_dir)[0]  # 'A' or 'B' or 'C'
#                 label = pid2label[pid]
#                 camid = cam2label[cam]
#                 # if cam in ['A', 'B']:
#                 #     clothes_id = clothes2label[osp.basename(pdir)]
#                 # else:
#                 #     clothes_id = clothes2label[osp.basename(pdir) + osp.basename(img_dir)[0]]
#                 if cam in ['A']:
#                     clothes_id = clothes2label[osp.basename(pdir)]
#                 elif cam in ['C']:
#                     clothes_id = clothes2label[osp.basename(pdir) + osp.basename(img_dir)[0]]
#                 else: continue
#                 dataset.append((img_dir, label, camid, clothes_id))
#                 pid2clothes[label, clothes_id] = 1
#
#         num_imgs = len(dataset)
#
#         return dataset, num_pids, num_imgs, num_clothes, pid2clothes
#
#     def _process_dir_test(self, test_path):
#         pdirs = glob.glob(osp.join(test_path, '*'))
#         pdirs.sort()
#
#         pid_container = set()
#         for pdir in glob.glob(osp.join(test_path, 'A', '*')):
#             pid = int(osp.basename(pdir))
#             pid_container.add(pid)
#         pid_container = sorted(pid_container)
#         pid2label = {pid: label for label, pid in enumerate(pid_container)}
#         cam2label = {'A': 0, 'B': 1, 'C': 2}
#
#         num_pids = len(pid_container)
#         num_clothes = num_pids * 2
#
#         query_dataset_same_clothes = []
#         query_dataset_diff_clothes = []
#         gallery_dataset = []
#         for cam in ['A', 'B', 'C']:
#             pdirs = glob.glob(osp.join(test_path, cam, '*'))
#             for pdir in pdirs:
#                 pid = int(osp.basename(pdir))
#                 img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
#                 for img_dir in img_dirs:
#                     # pid = pid2label[pid]
#                     camid = cam2label[cam]
#                     if cam == 'A':
#                         clothes_id = pid2label[pid] * 2
#                         gallery_dataset.append((img_dir, pid, camid, clothes_id))
#                     elif cam == 'B':
#                         clothes_id = pid2label[pid] * 2
#                         query_dataset_same_clothes.append((img_dir, pid, camid, clothes_id))
#                     else:
#                         clothes_id = pid2label[pid] * 2 + 1
#                         query_dataset_diff_clothes.append((img_dir, pid, camid, clothes_id))
#
#         pid2imgidx = {}
#         for idx, (img_dir, pid, camid, clothes_id) in enumerate(gallery_dataset):
#             if pid not in pid2imgidx:
#                 pid2imgidx[pid] = []
#             pid2imgidx[pid].append(idx)
#
#         # get 10 gallery index to perform single-shot test
#         gallery_idx = {}
#         random.seed(3)
#         for idx in range(0, 10):
#             gallery_idx[idx] = []
#             for pid in pid2imgidx:
#                 gallery_idx[idx].append(random.choice(pid2imgidx[pid]))
#
#         num_imgs_query_same = len(query_dataset_same_clothes)
#         num_imgs_query_diff = len(query_dataset_diff_clothes)
#         num_imgs_gallery = len(gallery_dataset)
#
#         return query_dataset_same_clothes, query_dataset_diff_clothes, gallery_dataset, \
#                num_pids, num_imgs_query_same, num_imgs_query_diff, num_imgs_gallery, \
#                num_clothes, gallery_idx
