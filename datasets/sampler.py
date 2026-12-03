from torch.utils.data.sampler import Sampler
from collections import defaultdict
import copy
import random
import numpy as np
import torch

def No_index(a, b):
    assert isinstance(a, list)
    return [i for i, j in enumerate(a) if j != b]

class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list) #dict with list value
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        cids = []
        for index, (_, pid, _, clothes_id) in enumerate(self.data_source): #[img_path, pid, camid, clothes_id]
            cids.append(clothes_id)
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        self.cids = list(set(cids))
        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length

class RandomMultipleGallerySampler(Sampler):
    def __init__(self, data_source, num_instances=4, choice_c=0):

        self.data_source = data_source
        self.index_pid = defaultdict(int)
        self.pid_cam = defaultdict(list)
        self.pid_index = defaultdict(list)
        self.num_instances = num_instances
        self.choice_c=choice_c

        for index, items in enumerate(data_source):# items: (_, pid, ..., pid2, cam)
            self.index_pid[index] = items[self.choice_c+1]
            self.pid_cam[items[self.choice_c+1]].append(items[-1])
            self.pid_index[items[self.choice_c+1]].append(index)

        self.pids = list(self.pid_index.keys())
        self.num_samples = len(self.pids)

    def __len__(self):
        return self.num_samples * self.num_instances

    def __iter__(self):
        indices = torch.randperm(len(self.pids)).tolist()
        ret = []

        for kid in indices:
            i = random.choice(self.pid_index[self.pids[kid]])

            i_pid, i_cam = self.data_source[i][self.choice_c+1],self.data_source[i][-1]

            ret.append(i)

            pid_i = self.index_pid[i]
            cams = self.pid_cam[pid_i]
            index = self.pid_index[pid_i]
            select_cams = No_index(cams, i_cam)

            if select_cams:

                if len(select_cams) >= self.num_instances:
                    cam_indexes = np.random.choice(select_cams, size=self.num_instances-1, replace=False)
                else:
                    cam_indexes = np.random.choice(select_cams, size=self.num_instances-1, replace=True)

                for kk in cam_indexes:
                    ret.append(index[kk])

            else:
                select_indexes = No_index(index, i)
                if (not select_indexes): continue
                if len(select_indexes) >= self.num_instances:
                    ind_indexes = np.random.choice(select_indexes, size=self.num_instances-1, replace=False)
                else:
                    ind_indexes = np.random.choice(select_indexes, size=self.num_instances-1, replace=True)

                for kk in ind_indexes:
                    ret.append(index[kk])


        return iter(ret)

class RandomIdentitySamplerCC_(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances with C different clothes num
    therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid, _, _).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances, num_per_clothes):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_per_clothes = num_per_clothes
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(dict) #dict with dict value
        self.pid_num = defaultdict(int)
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        # for index, data_dict in enumerate(self.data_source):
        #     pid = data_dict.get('pid')          # Need to forcibly specify pid as the second data
        #     clothes_id = data_dict.get('clothes_id')
        #     if clothes_id in self.index_dic[pid].keys():
        #         self.index_dic[pid][clothes_id].append(index)
        #     else:
        #         self.index_dic[pid][clothes_id] = [index]
        #     self.pid_num[pid] += 1
        # self.pids = list(self.index_dic.keys())

        for index, item in enumerate(self.data_source):
            pid = item[1]
            clothes_id = item[3]
            if clothes_id in self.index_dic[pid].keys():
                self.index_dic[pid][clothes_id].append(index)
            else:
                self.index_dic[pid][clothes_id] = [index]
            self.pid_num[pid] += 1
        self.pids = list(self.index_dic.keys())
        self.num_identities = len(self.pids)

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            num = self.pid_num[pid]
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            pid_dict = copy.deepcopy(self.index_dic[pid])
            clothes_ids = list(pid_dict.keys())
            flag_get = True
            idxs = []

            if len(clothes_ids)>1:
                # 确定哪个更长，按最长的构建矩阵
                max_lenth =[len(pid_dict[i]) for i in clothes_ids]
                # 构建矩阵
                index_martix = np.full((len(clothes_ids), max(max_lenth)), -1, dtype=int)
                # 填充矩阵
                for i in range(len(clothes_ids)):
                    index_martix[i][:len(pid_dict[clothes_ids[i]])] = pid_dict[clothes_ids[i]]
                # 按列重新排列展开
                for j in range(index_martix.shape[1]):
                    # ids = list(index_martix[:,j])
                    ids = index_martix[:,j].tolist()
                    ids = list(filter(lambda x: x!=-1, ids))
                    # if -1 in ids and len(ids)<2:
                    if len(ids) < 2:
                        # index = np.random.randint(clothes_ids)
                        # random.seed(j) # 固定挑选
                        random_id = random.choice(pid_dict[random.choice(clothes_ids)]) # 单个随机挑选匹配
                        ids.append(random_id)
                        # continue
                    # else:
                    idxs.append(ids)
                idxs = [j for i in idxs for j in i] # 二层嵌套list展开
                # print(idxs)
                    # idxs.append()

                # print(max_lenth)
                # raise KeyError("Unknown Task:", len(clothes_ids))
            # elif len(clothes_ids)==2:
            #     idxs = [x for y in zip(pid_dict[clothes_ids[0]], pid_dict[clothes_ids[1]]) for x in y]
            else:
                # idxs = pid_dict[clothes_ids[0]]
                raise KeyError("The number of clothes less than 2!")

            # while(flag_get):
            #     # random.shuffle(clothes_ids)
            #     batch_idxs = []
            #     for clothes_id in clothes_ids:
            #         clothes_id_idx = pid_dict[clothes_id]
            #         if len(clothes_id_idx) <= 0:# pid身着clothes_id服装的样本数小于或等于1
            #             flag_get = False
            #             continue
            #         elif len(clothes_id_idx) < self.num_per_clothes: # pid身着clothes_id服装的样本数小于采样instance数量
            #             # selected_clothes_id_idx = np.random.choice(clothes_id_idx, size=self.num_instances, replace=True)
            #             flag_get = False
            #             continue
            #         else:
            #             random.shuffle(clothes_id_idx)
            #             selected_clothes_id_idx = clothes_id_idx[0:self.num_per_clothes] # 在服装id下随机选择num_instance个ID
            #         selected_clothes_id_idx = list(selected_clothes_id_idx)
            #         flag_get = True
            #         pid_dict[clothes_id] = list(set(clothes_id_idx) - set(selected_clothes_id_idx))
            #         idxs += selected_clothes_id_idx
            #         break
            batch_idxs = []
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length

# class RandomIdentitySamplerCC_(Sampler):
#     """
#     Randomly sample N identities, then for each identity,
#     randomly sample K instances with C different clothes num
#     therefore batch size is N*K.
#     Args:
#     - data_source (list): list of (img_path, pid, camid, _, _).
#     - num_instances (int): number of instances per identity in a batch.
#     - batch_size (int): number of examples in a batch.
#     """
#
#     def __init__(self, data_source, batch_size, num_instances, num_per_clothes):
#         self.data_source = data_source
#         self.batch_size = batch_size
#         self.num_instances = num_instances
#         self.num_per_clothes = num_per_clothes
#         self.num_pids_per_batch = self.batch_size // self.num_instances
#         self.index_dic = defaultdict(dict) #dict with dict value
#         self.pid_num = defaultdict(int)
#         #{783: [0, 5, 116, 876, 1554, 2041],...,}
#         # for index, data_dict in enumerate(self.data_source):
#         #     pid = data_dict.get('pid')          # Need to forcibly specify pid as the second data
#         #     clothes_id = data_dict.get('clothes_id')
#         #     if clothes_id in self.index_dic[pid].keys():
#         #         self.index_dic[pid][clothes_id].append(index)
#         #     else:
#         #         self.index_dic[pid][clothes_id] = [index]
#         #     self.pid_num[pid] += 1
#         # self.pids = list(self.index_dic.keys())
#
#         for index, item in enumerate(self.data_source):
#             pid = item[1]
#             clothes_id = item[3]
#             if clothes_id in self.index_dic[pid].keys():
#                 self.index_dic[pid][clothes_id].append(index)
#             else:
#                 self.index_dic[pid][clothes_id] = [index]
#             self.pid_num[pid] += 1
#         self.pids = list(self.index_dic.keys())
#         self.num_identities = len(self.pids)
#
#         # estimate number of examples in an epoch
#         self.length = 0
#         for pid in self.pids:
#             num = self.pid_num[pid]
#             if num < self.num_instances:
#                 num = self.num_instances
#             self.length += num - num % self.num_instances
#
#     def __iter__(self):
#         batch_idxs_dict = defaultdict(list)
#
#         for pid in self.pids:
#             pid_dict = copy.deepcopy(self.index_dic[pid])
#             clothes_ids = list(pid_dict.keys())
#             flag_get = True
#             idxs = []
#
#             if len(clothes_ids)>1:
#                 # 确定哪个更长，按最长的构建矩阵
#                 max_lenth =[len(pid_dict[i]) for i in clothes_ids]
#                 # 构建矩阵
#                 index_martix = np.full((len(clothes_ids), max(max_lenth)), -1, dtype=int)
#                 # 填充矩阵
#                 for i in range(len(clothes_ids)):
#                     index_martix[i][:len(pid_dict[clothes_ids[i]])] = pid_dict[clothes_ids[i]]
#                 # 按列重新排列展开
#                 for j in range(index_martix.shape[1]):
#                     # ids = list(index_martix[:,j])
#                     ids = index_martix[:,j].tolist()
#                     ids = list(filter(lambda x: x!=-1, ids))
#                     # if -1 in ids and len(ids)<2:
#                     if len(ids) < len(clothes_ids):
#                         # index = np.random.randint(clothes_ids)
#                         # random.seed(j) # 固定挑选
#                         while(len(ids)<len(clothes_ids)): # 补齐
#                             random_id = random.choice(pid_dict[random.choice(clothes_ids)]) # 单个随机挑选匹配
#                             ids.append(random_id)
#                         # continue
#                     # else:
#                     idxs.append(ids)
#                 idxs = [j for i in idxs for j in i] # 二层嵌套list展开
#                 # print(idxs)
#                     # idxs.append()
#
#                 # print(max_lenth)
#                 # raise KeyError("Unknown Task:", len(clothes_ids))
#             # elif len(clothes_ids)==2:
#             #     idxs = [x for y in zip(pid_dict[clothes_ids[0]], pid_dict[clothes_ids[1]]) for x in y]
#             else:
#                 # idxs = pid_dict[clothes_ids[0]]
#                 raise KeyError("The number of clothes less than 2!")
#
#             # while(flag_get):
#             #     # random.shuffle(clothes_ids)
#             #     batch_idxs = []
#             #     for clothes_id in clothes_ids:
#             #         clothes_id_idx = pid_dict[clothes_id]
#             #         if len(clothes_id_idx) <= 0:# pid身着clothes_id服装的样本数小于或等于1
#             #             flag_get = False
#             #             continue
#             #         elif len(clothes_id_idx) < self.num_per_clothes: # pid身着clothes_id服装的样本数小于采样instance数量
#             #             # selected_clothes_id_idx = np.random.choice(clothes_id_idx, size=self.num_instances, replace=True)
#             #             flag_get = False
#             #             continue
#             #         else:
#             #             random.shuffle(clothes_id_idx)
#             #             selected_clothes_id_idx = clothes_id_idx[0:self.num_per_clothes] # 在服装id下随机选择num_instance个ID
#             #         selected_clothes_id_idx = list(selected_clothes_id_idx)
#             #         flag_get = True
#             #         pid_dict[clothes_id] = list(set(clothes_id_idx) - set(selected_clothes_id_idx))
#             #         idxs += selected_clothes_id_idx
#             #         break
#             batch_idxs = []
#             if len(idxs) < self.num_instances:
#                 idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
#             for idx in idxs:
#                 batch_idxs.append(idx)
#                 if len(batch_idxs) == self.num_instances:
#                     batch_idxs_dict[pid].append(batch_idxs)
#                     batch_idxs = []
#
#         avai_pids = copy.deepcopy(self.pids)
#         final_idxs = []
#
#         while len(avai_pids) >= self.num_pids_per_batch:
#             selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
#             for pid in selected_pids:
#                 batch_idxs = batch_idxs_dict[pid].pop(0)
#                 final_idxs.extend(batch_idxs)
#                 if len(batch_idxs_dict[pid]) == 0:
#                     avai_pids.remove(pid)
#
#         return iter(final_idxs)
#
#     def __len__(self):
#         return self.length

# class RandomIdentitySamplerCC_(Sampler):
#     """
#     Randomly sample N identities, then for each identity,
#     randomly sample K instances with C different clothes num
#     therefore batch size is N*K.
#     Args:
#     - data_source (list): list of (img_path, pid, camid, _, _).
#     - num_instances (int): number of instances per identity in a batch.
#     - batch_size (int): number of examples in a batch.
#     """
#
#     def __init__(self, data_source, batch_size, num_instances, num_per_clothes):
#         self.data_source = data_source
#         self.batch_size = batch_size
#         self.num_instances = num_instances
#         self.num_per_clothes = num_per_clothes
#         self.num_pids_per_batch = self.batch_size // self.num_instances
#         self.index_dic = defaultdict(dict) #dict with dict value
#         self.pid_num = defaultdict(int)
#         #{783: [0, 5, 116, 876, 1554, 2041],...,}
#         # for index, data_dict in enumerate(self.data_source):
#         #     pid = data_dict.get('pid')          # Need to forcibly specify pid as the second data
#         #     clothes_id = data_dict.get('clothes_id')
#         #     if clothes_id in self.index_dic[pid].keys():
#         #         self.index_dic[pid][clothes_id].append(index)
#         #     else:
#         #         self.index_dic[pid][clothes_id] = [index]
#         #     self.pid_num[pid] += 1
#         # self.pids = list(self.index_dic.keys())
#
#         for index, item in enumerate(self.data_source):
#             pid = item[1]
#             clothes_id = item[3]
#             if clothes_id in self.index_dic[pid].keys():
#                 self.index_dic[pid][clothes_id].append(index)
#             else:
#                 self.index_dic[pid][clothes_id] = [index]
#             self.pid_num[pid] += 1
#         self.pids = list(self.index_dic.keys())
#         self.num_identities = len(self.pids)
#
#         # estimate number of examples in an epoch
#         self.length = 0
#         for pid in self.pids:
#             num = self.pid_num[pid]
#             if num < self.num_instances:
#                 num = self.num_instances
#             self.length += num - num % self.num_instances
#
#     def __iter__(self):
#         batch_idxs_dict = defaultdict(list)
#
#         for pid in self.pids:
#             pid_dict = copy.deepcopy(self.index_dic[pid])
#             clothes_ids = list(pid_dict.keys())
#             flag_get = True
#             idxs = []
#             while(flag_get):
#                 # random.shuffle(clothes_ids)
#                 batch_idxs = []
#                 for clothes_id in clothes_ids:
#                     clothes_id_idx = pid_dict[clothes_id]
#                     if len(clothes_id_idx) <= 1: # 如果id中某一服装数量小于1，退出循环
#                         # flag_get = False
#                         # continue
#                         clothes_ids.pop(0)
#                         if len(clothes_ids) <= 1: # 如果id中服装id样本分配完至数量小于1，退出循环
#                             flag_get = False
#                             continue
#                     elif len(clothes_id_idx) < self.num_per_clothes: # 如果id中某一服装数量小于指定数量，补齐
#                         selected_clothes_id_idx = np.random.choice(clothes_id_idx, size=self.num_instances, replace=True)
#                         # flag_get = False
#                         # continue
#                     else:
#                         random.shuffle(clothes_id_idx)
#                         selected_clothes_id_idx = clothes_id_idx[0:self.num_per_clothes]
#                     selected_clothes_id_idx = list(selected_clothes_id_idx)
#                     flag_get = True
#                     pid_dict[clothes_id] = list(set(clothes_id_idx) - set(selected_clothes_id_idx))
#                     idxs += selected_clothes_id_idx
#                     clothes_ids.append(clothes_id)
#                     clothes_ids.pop(0)
#                     break
#             batch_idxs = []
#             if len(idxs) < self.num_instances:
#                 idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
#             for idx in idxs:
#                 batch_idxs.append(idx)
#                 if len(batch_idxs) == self.num_instances:
#                     batch_idxs_dict[pid].append(batch_idxs)
#                     batch_idxs = []
#
#         avai_pids = copy.deepcopy(self.pids)
#         final_idxs = []
#
#         while len(avai_pids) >= self.num_pids_per_batch:
#             selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
#             for pid in selected_pids:
#                 batch_idxs = batch_idxs_dict[pid].pop(0)
#                 final_idxs.extend(batch_idxs)
#                 if len(batch_idxs_dict[pid]) == 0:
#                     avai_pids.remove(pid)
#
#         return iter(final_idxs)
#
#     def __len__(self):
#         return self.length

import torch

# class RandomIdentitySamplerCC(Sampler):
#     """
#     Randomly sample N identities, then for each identity,
#     randomly sample K instances with C different clothes num
#     therefore batch size is N*K.
#     Args:
#     - data_source (list): list of (img_path, pid, camid, _, _).
#     - num_instances (int): number of instances per identity in a batch.
#     - batch_size (int): number of examples in a batch.
#     """
#
#     def __init__(self, data_source, batch_size, num_instances, num_per_clothes):
#         self.data_source = data_source
#         self.batch_size = batch_size
#         self.num_instances = num_instances
#         self.num_per_clothes = num_per_clothes
#         self.num_pids_per_batch = self.batch_size // self.num_instances
#         self.index_dic = defaultdict(dict) #dict with dict value
#         self.pid_num = defaultdict(int)
#         #{783: [0, 5, 116, 876, 1554, 2041],...,}
#         # for index, data_dict in enumerate(self.data_source):
#         #     pid = data_dict.get('pid')          # Need to forcibly specify pid as the second data
#         #     clothes_id = data_dict.get('clothes_id')
#         #     if clothes_id in self.index_dic[pid].keys():
#         #         self.index_dic[pid][clothes_id].append(index)
#         #     else:
#         #         self.index_dic[pid][clothes_id] = [index]
#         #     self.pid_num[pid] += 1
#         # self.pids = list(self.index_dic.keys())
#
#         for index, item in enumerate(self.data_source):
#             pid = item[1]
#             clothes_id = item[3]
#             if clothes_id in self.index_dic[pid].keys():
#                 self.index_dic[pid][clothes_id].append(index)
#             else:
#                 self.index_dic[pid][clothes_id] = [index]
#             self.pid_num[pid] += 1
#         self.pids = list(self.index_dic.keys())
#         self.num_identities = len(self.pids)
#
#         # estimate number of examples in an epoch
#         self.length = 0
#         for pid in self.pids:
#             num = self.pid_num[pid]
#             if num < self.num_instances:
#                 num = self.num_instances
#             self.length += num - num % self.num_instances
#
#     def __iter__(self):
#         batch_idxs_dict = defaultdict(list)
#
#         for pid in self.pids:
#             pid_dict = copy.deepcopy(self.index_dic[pid])
#             clothes_ids = list(pid_dict.keys())
#             flag_get = True
#             idxs = []
#             while(flag_get):
#                 random.shuffle(clothes_ids)
#                 batch_idxs = []
#                 for clothes_id in clothes_ids:
#                     clothes_id_idx = pid_dict[clothes_id]
#                     if len(clothes_id_idx) <= 1: # 如果id的服装数量小于1，正常采样
#                         flag_get = False
#                         continue
#                     elif len(clothes_id_idx) < self.num_per_clothes:
#                         selected_clothes_id_idx = np.random.choice(clothes_id_idx, size=self.num_instances, replace=True)
#                         # flag_get = False
#                         # continue
#                     else:
#                         random.shuffle(clothes_id_idx)
#                         selected_clothes_id_idx = clothes_id_idx[0:self.num_per_clothes]
#                     selected_clothes_id_idx = list(selected_clothes_id_idx)
#                     flag_get = True
#                     pid_dict[clothes_id] = list(set(clothes_id_idx) - set(selected_clothes_id_idx))
#                     idxs += selected_clothes_id_idx
#                     break
#             batch_idxs = []
#             if len(idxs) < self.num_instances:
#                 idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
#             for idx in idxs:
#                 batch_idxs.append(idx)
#                 if len(batch_idxs) == self.num_instances:
#                     batch_idxs_dict[pid].append(batch_idxs)
#                     batch_idxs = []
#
#         avai_pids = copy.deepcopy(self.pids)
#         final_idxs = []
#
#         while len(avai_pids) >= self.num_pids_per_batch:
#             selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
#             for pid in selected_pids:
#                 batch_idxs = batch_idxs_dict[pid].pop(0)
#                 final_idxs.extend(batch_idxs)
#                 if len(batch_idxs_dict[pid]) == 0:
#                     avai_pids.remove(pid)
#
#         return iter(final_idxs)
#
#     def __len__(self):
#         return self.length

class RandomIdentitySamplerCC(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances with C different clothes num
    therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid, _, _).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances, num_per_clothes):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_per_clothes = num_per_clothes
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(dict) #dict with dict value
        self.pid_num = defaultdict(int)
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        # for index, data_dict in enumerate(self.data_source):
        #     pid = data_dict.get('pid')          # Need to forcibly specify pid as the second data
        #     clothes_id = data_dict.get('clothes_id')
        #     if clothes_id in self.index_dic[pid].keys():
        #         self.index_dic[pid][clothes_id].append(index)
        #     else:
        #         self.index_dic[pid][clothes_id] = [index]
        #     self.pid_num[pid] += 1
        # self.pids = list(self.index_dic.keys())
        cids = []
        for index, item in enumerate(self.data_source):
            pid = item[1]
            clothes_id = item[3]
            cids.append(clothes_id)
            if clothes_id in self.index_dic[pid].keys():
                self.index_dic[pid][clothes_id].append(index)
            else:
                self.index_dic[pid][clothes_id] = [index]
            self.pid_num[pid] += 1
        self.pids = list(self.index_dic.keys())
        self.num_identities = len(self.pids)
        self.cids = list(set(cids))

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            num = self.pid_num[pid]
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)
        for pid in self.pids:
            pid_dict = copy.deepcopy(self.index_dic[pid])
            clothes_ids = list(pid_dict.keys())
            flag_get = True
            idxs = []
            while(flag_get):
                random.shuffle(clothes_ids)
                batch_idxs = []
                for clothes_id in clothes_ids:
                    clothes_id_idx = pid_dict[clothes_id]
                    if len(clothes_id_idx) <= 1: # 如果id中某一服装数量小于1，退出循环
                        flag_get = False
                        continue
                        # clothes_ids.pop(0)
                        # if len(clothes_ids) <= 1: # 如果id中服装id样本分配完至数量小于1，退出循环
                        #     flag_get = False
                        #     continue
                    elif len(clothes_id_idx) < self.num_per_clothes: # 如果id中某一服装数量小于指定数量，补齐
                        selected_clothes_id_idx = np.random.choice(clothes_id_idx, size=self.num_instances, replace=True)
                        # flag_get = False
                        # continue
                    else:
                        random.shuffle(clothes_id_idx)
                        selected_clothes_id_idx = clothes_id_idx[0:self.num_per_clothes]
                    selected_clothes_id_idx = list(selected_clothes_id_idx)
                    flag_get = True
                    pid_dict[clothes_id] = list(set(clothes_id_idx) - set(selected_clothes_id_idx))
                    idxs += selected_clothes_id_idx
                    # clothes_ids.append(clothes_id)
                    # clothes_ids.pop(0)
                    break
            batch_idxs = []
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length

class IdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list)
        for index, (_, pid) in enumerate(self.data_source):
            self.index_dic[pid.item()].append(index)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        self.length = len(final_idxs)
        return iter(final_idxs)

    def __len__(self):
        return self.length