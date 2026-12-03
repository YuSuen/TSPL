import os
import re
import glob
# import h5py
import random
import math
import logging
import numpy as np
import os.path as osp
from scipy.io import loadmat

class DeepChange(object):
    """ DeepChange

    Reference:
        Xu et al. DeepChange: A Long-Term Person Re-Identification Benchmark. arXiv:2105.14685, 2021.

    URL: https://github.com/PengBoXiangShang/deepchange
    """
    dataset_dir = 'DeepChangeDataset'
    def __init__(self, root='data', **kwargs):
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'train-set')
        self.train_list = osp.join(self.dataset_dir, 'train-set-bbox.txt')
        self.val_query_dir = osp.join(self.dataset_dir, 'val-set-query')
        self.val_query_list = osp.join(self.dataset_dir, 'val-set-query-bbox.txt')
        self.val_gallery_dir = osp.join(self.dataset_dir, 'val-set-gallery')
        self.val_gallery_list = osp.join(self.dataset_dir, 'val-set-gallery-bbox.txt')
        self.test_query_dir = osp.join(self.dataset_dir, 'test-set-query')
        self.test_query_list = osp.join(self.dataset_dir, 'test-set-query-bbox.txt')
        self.test_gallery_dir = osp.join(self.dataset_dir, 'test-set-gallery')
        self.test_gallery_list = osp.join(self.dataset_dir, 'test-set-gallery-bbox.txt')
        self.val_dir = osp.join(self.dataset_dir, 'val-set')
        self.val_list = osp.join(self.dataset_dir, 'val-set-bbox.txt')
        self._check_before_run()

        train_names = self._get_names(self.train_list)
        val_names = self._get_names(self.val_list)
        val_query_names = self._get_names(self.val_query_list)
        val_gallery_names = self._get_names(self.val_gallery_list)
        test_query_names = self._get_names(self.test_query_list)
        test_gallery_names = self._get_names(self.test_gallery_list)


        train, train_cc, train_sc, num_train_pids_cc, num_train_pids_sc, num_train_imgs_cc, num_train_imgs_sc,\
        num_train_clothes_cc, num_train_clothes_sc, num_train_cams, pid2clothes = self.get_pid2label_and_clothes2label_([self.train_dir, self.val_dir], train_names, val_names)

        pid2label, clothes2label = self.get_pid2label_and_clothes2label(val_query_names, val_gallery_names)
        val_query, num_val_query_pids, num_val_query_clothes  = self._process_dir(self.val_query_dir, val_query_names, clothes2label)
        val_gallery, num_val_gallery_pids, num_val_gallery_clothes = self._process_dir(self.val_gallery_dir, val_gallery_names, clothes2label)
        num_val_pids = len(pid2label)
        num_val_clothes = len(clothes2label)

        pid2label, clothes2label = self.get_pid2label_and_clothes2label(test_query_names, test_gallery_names)
        test_query, num_test_query_pids, num_test_query_clothes = self._process_dir(self.test_query_dir, test_query_names, clothes2label)
        test_gallery, num_test_gallery_pids, num_test_gallery_clothes = self._process_dir(self.test_gallery_dir, test_gallery_names, clothes2label)
        num_test_pids = len(pid2label)
        num_test_clothes = len(clothes2label)

        num_train_clothes = pid2clothes.shape[1]
        num_train_pids = pid2clothes.shape[0]

        num_total_pids = num_train_pids + num_val_pids + num_test_pids
        num_total_clothes = num_train_clothes + num_val_clothes + num_test_clothes
        num_total_imgs = len(train) + len(val_query) + len(val_gallery) + len(test_query) + len(test_gallery)

        logger = logging.getLogger('reid.dataset')
        logger.info("=> DeepChange loaded")
        logger.info("Dataset statistics:")
        logger.info("  --------------------------------------------")
        logger.info("  subset        | # ids | # images | # clothes")
        logger.info("  ----------------------------------------")
        logger.info("  train         | {:5d} | {:8d} | {:9d} ".format(num_train_pids, len(train), num_train_clothes))
        logger.info("  query(val)    | {:5d} | {:8d} | {:9d} ".format(num_val_query_pids, len(val_query), num_val_query_clothes))
        logger.info("  gallery(val)  | {:5d} | {:8d} | {:9d} ".format(num_val_gallery_pids, len(val_gallery), num_val_gallery_clothes))
        logger.info("  query         | {:5d} | {:8d} | {:9d} ".format(num_test_query_pids, len(test_query), num_test_query_clothes))
        logger.info("  gallery       | {:5d} | {:8d} | {:9d} ".format(num_test_gallery_pids, len(test_gallery), num_test_gallery_clothes))
        logger.info("  --------------------------------------------")
        logger.info("  total         | {:5d} | {:8d} | {:9d} ".format(num_total_pids, num_total_imgs, num_total_clothes))
        logger.info("  --------------------------------------------")

        self.train = train
        self.train_cc = train_cc
        self.train_sc = train_sc

        self.val_query = val_query
        self.val_gallery = val_gallery
        self.query = test_query
        self.gallery = test_gallery

        self.num_train_cams = num_train_cams
        self.num_train_pids = num_train_pids
        self.num_train_clothes = num_train_clothes
        self.pid2clothes = pid2clothes

    def _get_names(self, fpath):
        names = []
        with open(fpath, 'r') as f:
            for line in f:
                new_line = line.rstrip()
                names.append(new_line)
        return names
    def get_pid2label_and_clothes2label(self, img_names1, img_names2=None):
        if img_names2 is not None:
            img_names = img_names1 + img_names2
        else:
            img_names = img_names1

        pid_container = set()
        clothes_container = set()
        for img_name in img_names:
            names = img_name.split('.')[0].split('_')
            clothes = names[0] + names[2]
            pid = int(names[0][1:])
            pid_container.add(pid)
            clothes_container.add(clothes)
        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes:label for label, clothes in enumerate(clothes_container)}

        if img_names2 is not None:
            return pid2label, clothes2label

        num_pids = len(pid_container)
        num_clothes = len(clothes_container)
        pid2clothes = np.zeros((num_pids, num_clothes))
        for img_name in img_names:
            names = img_name.split('.')[0].split('_')
            clothes = names[0] + names[2]
            pid = int(names[0][1:])
            pid = pid2label[pid]
            clothes_id = clothes2label[clothes]
            pid2clothes[pid, clothes_id] = 1

        return pid2label, clothes2label, pid2clothes

    def get_pid2label_and_clothes2label_(self, home_dir, img_names1, img_names2=None):

        img_names_list = [img_names1, img_names2]

        data_sc = []
        file_sc = open('/.../deepchange_sc.txt')
        for line in file_sc:
            data_sc.append(line.replace('\n', ''))

        data_cc = []
        file_cc = open('/../deepchange_cc.txt')
        for line in file_cc:
            data_cc.append(line.replace('\n', ''))

        pid_container = set()
        clothes_container = set()
        cams_container = set()
        pid_container_cc = set()
        clothes_container_cc = set()
        pid_container_sc = set()
        clothes_container_sc = set()

        for dir_name, img_names in zip(home_dir, img_names_list):

            for img_name in img_names:
                names = img_name.split('.')[0].split('_')
                clothes = names[0] + names[2]
                pid = int(names[0][1:])
                cam = int(names[1][1:])
                pid_container.add(pid)
                clothes_container.add(clothes)
                cams_container.add(cam)
                #################################################
                if img_name.split(',')[0] in data_sc:
                    pid_container_sc.add(pid)
                    clothes_container_sc.add(clothes)
                #################################################
                if img_name.split(',')[0] in data_cc:
                    pid_container_cc.add(pid)
                    clothes_container_cc.add(clothes)

        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes:label for label, clothes in enumerate(clothes_container)}
        # cams2label = {camid:label for label, camid in enumerate(cams_container)}

        pid_container_cc = sorted(pid_container_cc)
        clothes_container_cc = sorted(clothes_container_cc)
        pid_container_sc = sorted(pid_container_sc)
        clothes_container_sc = sorted(clothes_container_sc)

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

        for dir_name, img_names in zip(home_dir, img_names_list):
            for img_name in img_names:
                img_path = osp.join(dir_name, img_name.split(',')[0])
                names = img_name.split('.')[0].split('_')
                clothes = names[0] + names[2]
                pid = int(names[0][1:])
                pid = pid2label[pid]
                camid = int(names[1][1:])
                camid -= 1 # index starts from 0
                clothes_id = clothes2label[clothes]
                #################################################
                if img_name.split(',')[0] in data_sc:
                    dataset_sc.append((img_path, pid, camid, clothes_id))
                if img_name.split(',')[0] in data_cc:
                    dataset_cc.append((img_path, pid, camid, clothes_id))
                #################################################

                dataset.append((img_path, pid, camid, clothes_id))
                pid2clothes[pid, clothes_id] = 1

        num_imgs_sc, num_imgs_cc = len(dataset_sc), len(dataset_cc)
        return dataset, dataset_cc, dataset_sc, num_pids_cc, num_pids_sc, num_imgs_cc, num_imgs_sc, num_clothes_cc, num_clothes_sc, num_cams, pid2clothes


    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.val_query_dir):
            raise RuntimeError("'{}' is not available".format(self.val_query_dir))
        if not osp.exists(self.val_gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.val_gallery_dir))
        if not osp.exists(self.test_query_dir):
            raise RuntimeError("'{}' is not available".format(self.test_query_dir))
        if not osp.exists(self.test_gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.test_gallery_dir))

    def _process_dir(self, home_dir, img_names, clothes2label, pid2label=None):
        dataset = []
        pid_container = set()
        clothes_container = set()
        for img_name in img_names:
            img_path = osp.join(home_dir, img_name.split(',')[0])
            names = img_name.split('.')[0].split('_')
            tracklet_id = int(img_name.split(',')[1])
            clothes = names[0] + names[2]
            clothes_id = clothes2label[clothes]
            clothes_container.add(clothes_id)
            pid = int(names[0][1:])
            pid_container.add(pid)
            camid = int(names[1][1:])
            camid -= 1 # 从0开始
            if pid2label is not None:
                pid = pid2label[pid]
            # on DeepChange, we allow the true matches coming from the same camera
            # but different tracklets as query following the original paper.
            # So we use tracklet_id to replace camid for each sample.
            # dataset.append((img_path, pid, tracklet_id, clothes_id))
            dataset.append((img_path, pid, camid, clothes_id))
        num_pids = len(pid_container)
        num_clothes = len(clothes_container)

        return dataset, num_pids, num_clothes