import os.path
import re
import glob
import numpy as np
import os.path as osp
import logging
from collections import defaultdict
import json

class LTCC(object):
    """ LTCC

    Reference:
        Qian et al. Long-Term Cloth-Changing Person Re-identification. arXiv:2005.12633, 2020.

    URL: https://naiq.github.io/LTCC_Perosn_ReID.html#
    """
    dataset_dir = 'LTCC_ReID'

    def __init__(self, root='data', **kwargs):
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'test')
        self._check_before_run()

        train, train_cc, train_sc, num_train_pids_cc, num_train_pids_sc, num_train_imgs_cc, num_train_imgs_sc,\
        num_train_clothes_cc, num_train_clothes_sc, num_train_cams, pid2clothes = self._process_dir_train(self.train_dir)

        query, gallery, num_test_pids, num_query_imgs, num_gallery_imgs, num_test_clothes = \
            self._process_dir_test(self.query_dir, self.gallery_dir)

        # num_total_imgs = num_train_imgs_cc + num_train_imgs_cc + num_query_imgs + num_gallery_imgs
        num_train_imgs = num_train_imgs_cc + num_train_imgs_sc
        num_test_imgs = num_query_imgs + num_gallery_imgs
        num_total_imgs = num_train_imgs + num_test_imgs
        num_train_clothes = pid2clothes.shape[1]
        num_train_pids = pid2clothes.shape[0]
        num_total_pids = num_train_pids + num_test_pids
        num_total_clothes = num_train_clothes + num_test_clothes

        logger = logging.getLogger('transreid.dataset')
        logger.info("=> LTCC loaded")
        logger.info("Dataset statistics:")
        logger.info("  ----------------------------------------")
        logger.info("  subset   | # ids | # images | # clothes")
        logger.info("  ----------------------------------------")
        logger.info("  train_sc | {:5d} | {:8d} | {:9d}".format(num_train_pids_sc, num_train_imgs_sc, num_train_clothes_sc))
        logger.info("  train_cc | {:5d} | {:8d} | {:9d}".format(num_train_pids_cc, num_train_imgs_cc, num_train_clothes_cc))
        logger.info("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_clothes))
        logger.info("  test     | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_test_clothes))
        logger.info("  query    | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs))
        logger.info("  gallery  | {:5d} | {:8d} |".format(num_test_pids, num_gallery_imgs))
        logger.info("  ----------------------------------------")
        logger.info("  total    | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
        logger.info("  ----------------------------------------")

        self.train = train
        self.train_cc = train_cc
        self.train_sc = train_sc
        self.query = query
        self.gallery = gallery

        self.num_train_pids = num_train_pids
        self.num_train_clothes = num_train_clothes
        self.num_train_cams = num_train_cams
        self.pid2clothes = pid2clothes

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))


    def _process_dir_train(self, dir_path):
        img_paths = glob.glob(osp.join(dir_path, '*.png'))
        img_paths.sort()
        pattern1 = re.compile(r'(\d+)_(\d+)_c(\d+)')
        pattern2 = re.compile(r'(\w+)_c')

        data_sc = []
        file_sc = open('./datasets/ltcc_cc.txt')
        for line in file_sc:
            data_sc.append(line.replace('\n', ''))

        data_cc = []
        file_cc = open('./datasets/ltcc_cc.txt')
        for line in file_cc:
            data_cc.append(line.replace('\n', ''))

        pid_container = set()
        clothes_container = set()
        cams_container = set()
        pid_container_cc = set()
        clothes_container_cc = set()
        pid_container_sc = set()
        clothes_container_sc = set()
        for img_path in img_paths:
            pid, cid, cam = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            pid_container.add(pid)
            clothes_container.add(clothes_id)
            cams_container.add(cam)
            #################################################
            if img_path.split('/')[-1] in data_sc:
                pid_container_sc.add(pid)
                clothes_container_sc.add(clothes_id)
            #################################################
            if img_path.split('/')[-1] in data_cc:
                pid_container_cc.add(pid)
                clothes_container_cc.add(clothes_id)

            # else:
            #     pid_container_cc.add(pid)
            #     clothes_container_cc.add(clothes_id)

        # 统一分配pid和cid
        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        # pid_cc = [pid2label[id] for id in pid_container_cc]
        clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}

        pid_container_cc = sorted(pid_container_cc)
        clothes_container_cc = sorted(clothes_container_cc)
        # pid2label_cc = {pid: label for label, pid in enumerate(pid_container_cc)}
        # clothes2label_cc = {clothes_id: label for label, clothes_id in enumerate(clothes_container_cc)}

        pid_container_sc = sorted(pid_container_sc)
        clothes_container_sc = sorted(clothes_container_sc)
        # pid2label_sc = {pid: label for label, pid in enumerate(pid_container_sc)}
        # clothes2label_sc = {clothes_id: label for label, clothes_id in enumerate(clothes_container_sc)}

        num_pids = len(pid_container)
        num_clothes = len(clothes_container)
        num_cams = len(cams_container)
        num_pids_cc = len(pid_container_cc)
        num_clothes_cc = len(clothes_container_cc)
        num_pids_sc = len(pid_container_sc)
        num_clothes_sc = len(clothes_container_sc)

        dataset_cc = []
        dataset_sc = []
        dataset = []
        pid2clothes = np.zeros((num_pids, num_clothes))

        # organized_data = defaultdict(lambda: defaultdict(list))

        for img_path in img_paths:
            pid, _, camid = map(int, pattern1.search(img_path).groups())
            clothes = pattern2.search(img_path).group(1)
            camid -= 1  # index starts from 0
            pid = pid2label[pid]
            clothes_id = clothes2label[clothes]

            # image_id = pid
            # clothes_label = clothes_id
            # image_path = os.path.basename(img_path)

            # organized_data[image_id][clothes_label].append(image_path)

            #################################################
            # if img_path.split('/')[-1] in data:
            #     dataset_sc.append((img_path, pid, camid, clothes_id))
            # else:
            #     dataset_cc.append((img_path, pid, camid, clothes_id))
            if img_path.split('/')[-1] in data_sc:
                dataset_sc.append((img_path, pid, camid, clothes_id))
            if img_path.split('/')[-1] in data_cc:
                dataset_cc.append((img_path, pid, camid, clothes_id))
            # dataset_cc.append((img_path, pid, camid, clothes_id))
            #################################################
            # pid, _, camid = map(int, pattern1.search(img_path).groups())
            # clothes = pattern2.search(img_path).group(1)
            # camid -= 1  # index starts from 0
            # pid = pid2label[pid]
            # clothes_id = clothes2label[clothes]
            # print((img_path, pid, camid, clothes_id))
            dataset.append((img_path, pid, camid, clothes_id))
            pid2clothes[pid, clothes_id] = 1

        # with open('./ltcc_organized_images.json', 'w') as json_file:
        #     json.dump(organized_data, json_file, indent=4)

        # num_imgs = len(dataset_sc) + len(dataset_cc)
        num_imgs_sc, num_imgs_cc = len(dataset_sc), len(dataset_cc)

        # return dataset, num_pids, num_imgs, num_clothes, pid2clothes
        return dataset, dataset_cc, dataset_sc, num_pids_cc, num_pids_sc, num_imgs_cc, num_imgs_sc, num_clothes_cc, num_clothes_sc, num_cams, pid2clothes

    def _process_dir_test(self, query_path, gallery_path):
        query_img_paths = glob.glob(osp.join(query_path, '*.png'))
        gallery_img_paths = glob.glob(osp.join(gallery_path, '*.png'))
        query_img_paths.sort()
        gallery_img_paths.sort()
        pattern1 = re.compile(r'(\d+)_(\d+)_c(\d+)')
        pattern2 = re.compile(r'(\w+)_c')

        pid_container = set()
        clothes_container = set()
        for img_path in query_img_paths:
            pid, _, _ = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            pid_container.add(pid)
            clothes_container.add(clothes_id)
        for img_path in gallery_img_paths:
            pid, _, _ = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            pid_container.add(pid)
            clothes_container.add(clothes_id)
        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}

        num_pids = len(pid_container)
        num_clothes = len(clothes_container)

        query_dataset = []
        gallery_dataset = []
        for img_path in query_img_paths:
            pid, _, camid = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            camid -= 1  # index starts from 0
            clothes_id = clothes2label[clothes_id]
            query_dataset.append((img_path, pid, camid, clothes_id))

        for img_path in gallery_img_paths:
            pid, _, camid = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            camid -= 1  # index starts from 0
            clothes_id = clothes2label[clothes_id]
            gallery_dataset.append((img_path, pid, camid, clothes_id))

        num_imgs_query = len(query_dataset)
        num_imgs_gallery = len(gallery_dataset)

        return query_dataset, gallery_dataset, num_pids, num_imgs_query, num_imgs_gallery, num_clothes

# class LTCC(object):
#     """ LTCC
#
#     Reference:
#         Qian et al. Long-Term Cloth-Changing Person Re-identification. arXiv:2005.12633, 2020.
#
#     URL: https://naiq.github.io/LTCC_Perosn_ReID.html#
#     """
#     dataset_dir = 'LTCC_ReID'
#
#     def __init__(self, root='data', **kwargs):
#         self.dataset_dir = osp.join(root, self.dataset_dir)
#         self.train_dir = osp.join(self.dataset_dir, 'train')
#         self.query_dir = osp.join(self.dataset_dir, 'query')
#         self.gallery_dir = osp.join(self.dataset_dir, 'test')
#         self._check_before_run()
#
#         train_cc, train_sc, num_train_pids_cc, num_train_pids_sc, num_train_imgs_cc, num_train_imgs_sc, \
#         num_train_clothes_cc, num_train_clothes_sc = self._process_dir_train(self.train_dir)
#         query, gallery, num_test_pids, num_query_imgs, num_gallery_imgs, num_test_clothes = \
#             self._process_dir_test(self.query_dir, self.gallery_dir)
#
#         # num_total_imgs = num_train_imgs_cc + num_train_imgs_cc + num_query_imgs + num_gallery_imgs
#         num_train_imgs = num_train_imgs_cc + num_train_imgs_sc
#         num_test_imgs = num_query_imgs + num_gallery_imgs
#         num_total_imgs = num_train_imgs + num_test_imgs
#         num_train_clothes = num_train_clothes_cc + num_train_clothes_sc
#         num_train_pids = num_train_pids_cc + num_train_pids_sc
#         num_total_pids = num_train_pids + num_test_pids
#         num_total_clothes = num_train_clothes + num_test_clothes
#
#         logger = logging.getLogger('transreid.dataset')
#         logger.info("=> LTCC loaded")
#         logger.info("Dataset statistics:")
#         logger.info("  ----------------------------------------")
#         logger.info("  subset   | # ids | # images | # clothes")
#         logger.info("  ----------------------------------------")
#         logger.info(
#             "  train_sc | {:5d} | {:8d} | {:9d}".format(num_train_pids_sc, num_train_imgs_sc, num_train_clothes_sc))
#         logger.info(
#             "  train_cc | {:5d} | {:8d} | {:9d}".format(num_train_pids_cc, num_train_imgs_cc, num_train_clothes_cc))
#         logger.info("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_clothes))
#         logger.info("  test     | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_test_clothes))
#         logger.info("  query    | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs))
#         logger.info("  gallery  | {:5d} | {:8d} |".format(num_test_pids, num_gallery_imgs))
#         logger.info("  ----------------------------------------")
#         logger.info("  total    | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
#         logger.info("  ----------------------------------------")
#
#         # self.train = train
#         self.train_cc = train_cc
#         self.train_sc = train_sc
#         self.query = query
#         self.gallery = gallery
#
#         # self.num_train_pids = num_train_pids
#         self.num_train_pids_cc = num_train_pids_cc
#         self.num_train_pids_sc = num_train_pids_sc
#         self.num_train_clothes = num_train_clothes
#         self.num_train_clothes_cc = num_train_clothes_cc
#         # self.pid2clothes = pid2clothes
#
#     def _check_before_run(self):
#         """Check if all files are available before going deeper"""
#         if not osp.exists(self.dataset_dir):
#             raise RuntimeError("'{}' is not available".format(self.dataset_dir))
#         if not osp.exists(self.train_dir):
#             raise RuntimeError("'{}' is not available".format(self.train_dir))
#         if not osp.exists(self.query_dir):
#             raise RuntimeError("'{}' is not available".format(self.query_dir))
#         if not osp.exists(self.gallery_dir):
#             raise RuntimeError("'{}' is not available".format(self.gallery_dir))
#
#     def _get_data(self, img_paths, pattern1, pattern2):
#         pid_container = set()
#         clothes_container = set()
#         for img_path in img_paths:
#             pid, _, _ = map(int, pattern1.search(img_path).groups())
#             clothes_id = pattern2.search(img_path).group(1)
#             pid_container.add(pid)
#             clothes_container.add(clothes_id)
#
#         return pid_container, clothes_container
#
#     def _make_data(self, img_paths, pid_container, clothes_container, pid2label, clothes2label, pattern1, pattern2):
#
#         num_pids = len(pid_container)
#         num_clothes = len(clothes_container)
#
#         dataset = []
#         pid2clothes = np.zeros((num_pids, num_clothes))
#         for img_path in img_paths:
#             pid, _, camid = map(int, pattern1.search(img_path).groups())
#             clothes = pattern2.search(img_path).group(1)
#             camid -= 1  # index starts from 0
#             pid = pid2label[pid]
#             clothes_id = clothes2label[clothes]
#             dataset.append((img_path, pid, camid, clothes_id))
#             pid2clothes[pid, clothes_id] = 1
#
#         return dataset
#
#     def _process_dir_train(self, dir_path):
#         img_paths = glob.glob(osp.join(dir_path, '*.png'))
#         img_paths.sort()
#         pattern1 = re.compile(r'(\d+)_(\d+)_c(\d+)')
#         pattern2 = re.compile(r'(\w+)_c')
#         #####################################################
#         file = open('/opt/data/private/CLIP-ReID/datasets/ignores_2.txt')
#         sc_data = []
#         cc_paths = []
#         sc_paths = []
#         for line in file:
#             sc_data.append(line.replace('\n', ''))
#         for path in img_paths:
#             img_name = path.split('/')[-1]
#             if img_name not in sc_data:
#                 cc_paths.append(path)
#             else:
#                 sc_paths.append(path)
#         # img_paths, pattern1, pattern2
#         pid_container_cc, clothes_container_cc = self._get_data(cc_paths, pattern1, pattern2)
#         pid_container_sc, clothes_container_sc = self._get_data(sc_paths, pattern1, pattern2)
#
#         pid_container_cc = sorted(pid_container_cc)
#         clothes_container_cc = sorted(clothes_container_cc)
#         pid2label_cc = {pid: label for label, pid in enumerate(pid_container_cc)}
#         clothes2label_cc = {clothes_id: label for label, clothes_id in enumerate(clothes_container_cc)}
#
#         pid_container_sc = sorted(pid_container_sc)
#         clothes_container_sc = sorted(clothes_container_sc)
#         pid2label_sc = {pid: label for label, pid in enumerate(pid_container_sc)}
#         clothes2label_sc = {clothes_id: label for label, clothes_id in enumerate(clothes_container_sc)}
#
#         num_pids_cc = len(pid_container_cc)
#         num_clothes_cc = len(clothes_container_cc)
#         num_pids_sc = len(pid_container_sc)
#         num_clothes_sc = len(clothes_container_sc)
#
#         # img_paths, pid_container, clothes_container, pid2label, clothes2label, pattern1, pattern2
#         dataset_cc = self._make_data(cc_paths, pid_container_cc, clothes_container_cc, pid2label_cc,
#                                         clothes2label_cc, pattern1, pattern2)
#         dataset_sc = self._make_data(sc_paths, pid_container_sc, clothes_container_sc, pid2label_sc,
#                                         clothes2label_sc, pattern1, pattern2)
#
#         # num_imgs = len(dataset_sc) + len(dataset_cc)
#         num_imgs_sc, num_imgs_cc = len(dataset_sc), len(dataset_cc)
#
#         # return dataset, num_pids, num_imgs, num_clothes, pid2clothes
#         return dataset_cc, dataset_sc, num_pids_cc, num_pids_sc, num_imgs_cc, num_imgs_sc, num_clothes_cc, num_clothes_sc
#
#     def _process_dir_test(self, query_path, gallery_path):
#         query_img_paths = glob.glob(osp.join(query_path, '*.png'))
#         gallery_img_paths = glob.glob(osp.join(gallery_path, '*.png'))
#         query_img_paths.sort()
#         gallery_img_paths.sort()
#         pattern1 = re.compile(r'(\d+)_(\d+)_c(\d+)')
#         pattern2 = re.compile(r'(\w+)_c')
#
#         pid_container = set()
#         clothes_container = set()
#         for img_path in query_img_paths:
#             pid, _, _ = map(int, pattern1.search(img_path).groups())
#             clothes_id = pattern2.search(img_path).group(1)
#             pid_container.add(pid)
#             clothes_container.add(clothes_id)
#         for img_path in gallery_img_paths:
#             pid, _, _ = map(int, pattern1.search(img_path).groups())
#             clothes_id = pattern2.search(img_path).group(1)
#             pid_container.add(pid)
#             clothes_container.add(clothes_id)
#         pid_container = sorted(pid_container)
#         clothes_container = sorted(clothes_container)
#         pid2label = {pid: label for label, pid in enumerate(pid_container)}
#         clothes2label = {clothes_id: label for label, clothes_id in enumerate(clothes_container)}
#
#         num_pids = len(pid_container)
#         num_clothes = len(clothes_container)
#
#         query_dataset = []
#         gallery_dataset = []
#         for img_path in query_img_paths:
#             pid, _, camid = map(int, pattern1.search(img_path).groups())
#             clothes_id = pattern2.search(img_path).group(1)
#             camid -= 1  # index starts from 0
#             clothes_id = clothes2label[clothes_id]
#             query_dataset.append((img_path, pid, camid, clothes_id))
#
#         for img_path in gallery_img_paths:
#             pid, _, camid = map(int, pattern1.search(img_path).groups())
#             clothes_id = pattern2.search(img_path).group(1)
#             camid -= 1  # index starts from 0
#             clothes_id = clothes2label[clothes_id]
#             gallery_dataset.append((img_path, pid, camid, clothes_id))
#
#         num_imgs_query = len(query_dataset)
#         num_imgs_gallery = len(gallery_dataset)
#
#         return query_dataset, gallery_dataset, num_pids, num_imgs_query, num_imgs_gallery, num_clothes