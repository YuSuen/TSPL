import glob
import logging
import numpy as np
import os.path as osp
from scipy.io import loadmat

cam_dict = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15,
            16: 16, 17: 17, 18: 18, 19: 19, 20: 20, 21: 21, 22: 22, 23: 23, 24: 24, 25: 25, 26: 26, 27: 27, 28: 28,
            29: 29, 30: 30, 31: 31, 32: 32, 33: 33, 34: 34, 35: 35, 36: 36, 41: 37, 43: 38, 44: 39, 58: 40, 59: 41}

class LaST(object):
    """ LaST

    Reference:
        Shu et al. Large-Scale Spatio-Temporal Person Re-identification: Algorithm and Benchmark. arXiv:2105.15076, 2021.

    URL: https://github.com/shuxjweb/last

    Note that LaST does not provide the clothes label for val and test set.
    """
    dataset_dir = "last"

    def __init__(self, root='data', **kwargs):
        super(LaST, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.val_query_dir = osp.join(self.dataset_dir, 'val', 'query')
        self.val_gallery_dir = osp.join(self.dataset_dir, 'val', 'gallery')
        self.test_query_dir = osp.join(self.dataset_dir, 'test', 'query')
        self.test_gallery_dir = osp.join(self.dataset_dir, 'test', 'gallery')
        self._check_before_run()

        train, train_cc, train_sc, num_train_pids_cc, num_train_pids_sc, num_train_imgs_cc, num_train_imgs_sc,\
        num_train_clothes_cc, num_train_clothes_sc, num_train_cams, pid2clothes = self.get_pid2label_and_clothes2label(self.train_dir)

        val_query, num_val_query_pids = self._process_dir(self.val_query_dir, relabel=False)
        val_gallery, num_val_gallery_pids = self._process_dir(self.val_gallery_dir, relabel=False, recam=len(val_query))
        test_query, num_test_query_pids = self._process_dir(self.test_query_dir, relabel=False)
        test_gallery, num_test_gallery_pids = self._process_dir(self.test_gallery_dir, relabel=False,
                                                                recam=len(test_query))

        num_train_clothes = pid2clothes.shape[1]
        num_train_pids = pid2clothes.shape[0]

        num_total_pids = num_train_pids + num_val_gallery_pids + num_test_gallery_pids
        num_total_imgs = len(train) + len(val_query) + len(val_gallery) + len(test_query) + len(test_gallery)

        logger = logging.getLogger('reid.dataset')
        logger.info("=> LaST loaded")
        logger.info("Dataset statistics:")
        logger.info("  --------------------------------------------")
        logger.info("  subset        | # ids | # images | # clothes")
        logger.info("  ----------------------------------------")
        logger.info("  train         | {:5d} | {:8d} | {:9d}".format(num_train_pids, len(train), num_train_clothes))
        logger.info("  query(val)    | {:5d} | {:8d} |".format(num_val_query_pids, len(val_query)))
        logger.info("  gallery(val)  | {:5d} | {:8d} |".format(num_val_gallery_pids, len(val_gallery)))
        logger.info("  query         | {:5d} | {:8d} |".format(num_test_query_pids, len(test_query)))
        logger.info("  gallery       | {:5d} | {:8d} |".format(num_test_gallery_pids, len(test_gallery)))
        logger.info("  --------------------------------------------")
        logger.info("  total         | {:5d} | {:8d} | ".format(num_total_pids, num_total_imgs))
        logger.info("  --------------------------------------------")

        self.train_cc = train_cc
        self.train_sc = train_sc

        self.train = train
        self.val_query = val_query
        self.val_gallery = val_gallery
        self.query = test_query
        self.gallery = test_gallery

        self.num_train_pids = num_train_pids
        # self.num_train_clothes = len(clothes2label)
        self.num_train_clothes = num_train_clothes
        self.pid2clothes = pid2clothes

        self.num_train_cams = num_train_cams

    def get_pid2label_and_clothes2label(self, dir_path):
        img_paths = glob.glob(osp.join(dir_path, '*/*.jpg'))  # [103367,]
        img_paths.sort()

        data_sc = []
        file_sc = open('./datasets/last_sc.txt')
        for line in file_sc:
            data_sc.append(line.replace('\n', ''))

        data_cc = []
        file_cc = open('./datasets/last_cc.txt')
        for line in file_cc:
            data_cc.append(line.replace('\n', ''))

        pid_container = set()
        clothes_container = set()
        camera_container = set()
        pid_container_cc = set()
        clothes_container_cc = set()
        pid_container_sc = set()
        clothes_container_sc = set()

        for img_path in img_paths:
            names = osp.basename(img_path).split('.')[0].split('_')
            clothes = names[0] + '_' + names[-1]
            pid = int(names[0])
            camid = int(names[-2])
            pid_container.add(pid)
            clothes_container.add(clothes)
            camera_container.add(camid)

            if img_path.split('/')[-1] in data_sc:
                pid_container_sc.add(pid)
                clothes_container_sc.add(clothes)

            if img_path.split('/')[-1] in data_cc:
                pid_container_cc.add(pid)
                clothes_container_cc.add(clothes)

        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes: label for label, clothes in enumerate(clothes_container)}

        pid_container_cc = sorted(pid_container_cc)
        clothes_container_cc = sorted(clothes_container_cc)
        pid_container_sc = sorted(pid_container_sc)
        clothes_container_sc = sorted(clothes_container_sc)

        num_pids = len(pid_container)
        num_clothes = len(clothes_container)

        num_cams = len(camera_container)

        num_pids_cc = len(pid_container_cc)
        num_clothes_cc = len(clothes_container_cc)
        num_pids_sc = len(pid_container_sc)
        num_clothes_sc = len(clothes_container_sc)

        dataset_cc = []
        dataset_sc = []
        dataset = []

        pid2clothes = np.zeros((num_pids, num_clothes))
        for img_path in img_paths:
            names = osp.basename(img_path).split('.')[0].split('_')
            clothes = names[0] + '_' + names[-1]
            pid = int(names[0])
            camid = cam_dict[int(names[-2])]
            pid = pid2label[pid]
            clothes_id = clothes2label[clothes]

            if img_path.split('/')[-1] in data_sc:
                dataset_sc.append((img_path, pid, camid, clothes_id))
            if img_path.split('/')[-1] in data_cc:
                dataset_cc.append((img_path, pid, camid, clothes_id))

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

    def _process_dir(self, dir_path, pid2label=None, clothes2label=None, relabel=False, recam=0):
        if 'query' in dir_path:
            img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        else:
            img_paths = glob.glob(osp.join(dir_path, '*/*.jpg'))
        img_paths.sort()

        dataset = []
        pid_container = set()
        for ii, img_path in enumerate(img_paths):
            names = osp.basename(img_path).split('.')[0].split('_')
            clothes = names[0] + '_' + names[-1]
            pid = int(names[0])
            pid_container.add(pid)
            camid = int(recam + ii)
            # camid = cam_dict[int(names[-2])]
            if relabel and pid2label is not None:
                pid = pid2label[pid]
            if relabel and clothes2label is not None:
                clothes_id = clothes2label[clothes]
            else:
                clothes_id = pid
            dataset.append((img_path, pid, camid, clothes_id))
        num_pids = len(pid_container)

        return dataset, num_pids