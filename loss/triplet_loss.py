from turtle import pd
import torch
from torch import nn
import torch.nn.functional as F

def normalize(x, axis=-1):
    """Normalizing to unit length along the specified dimension.
    Args:
      x: pytorch Variable
    Returns:
      x: pytorch Variable, same shape as input
    """
    x = 1. * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x


def euclidean_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n) #B, B
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist = dist - 2 * torch.matmul(x, y.t())
    # dist.addmm_(1, -2, x, y.t())
    dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist


def cosine_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    x_norm = torch.pow(x, 2).sum(1, keepdim=True).sqrt().expand(m, n)
    y_norm = torch.pow(y, 2).sum(1, keepdim=True).sqrt().expand(n, m).t()
    xy_intersection = torch.mm(x, y.t())
    dist = xy_intersection/(x_norm * y_norm)
    dist = (1. - dist) / 2
    return dist


def _batch_hard(mat_distance, mat_similarity, indice=False):
    # mat_similarity=reduce(lambda x, y: x * y, mat_similaritys)
    # mat_similarity=mat_similaritys[0]*mat_similaritys[1]*mat_similaritys[2]*mat_similaritys[3]
    sorted_mat_distance, positive_indices = torch.sort(mat_distance + (-9999999.) * (1 - mat_similarity), dim=1,
                                                       descending=True)
    hard_p = sorted_mat_distance[:, 0]
    hard_p_indice = positive_indices[:, 0]
    sorted_mat_distance, negative_indices = torch.sort(mat_distance + (9999999.) * (mat_similarity), dim=1,
                                                       descending=False)
    hard_n = sorted_mat_distance[:, 0]
    hard_n_indice = negative_indices[:, 0]
    if (indice):
        return hard_p, hard_n, hard_p_indice, hard_n_indice
    return hard_p, hard_n


class TripletLoss(nn.Module):
    '''
	Compute Triplet loss augmented with Batch Hard
	Details can be seen in 'In defense of the Triplet Loss for Person Re-Identification'
	'''

    def __init__(self, margin, normalize_feature=False):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.normalize_feature = normalize_feature
        self.margin_loss = nn.MarginRankingLoss(margin=margin).cuda()

    def _batch_hard(self, mat_distance, mat_similarity, indice=False):
        # mat_similarity=reduce(lambda x, y: x * y, mat_similaritys)
        # mat_similarity=mat_similaritys[0]*mat_similaritys[1]*mat_similaritys[2]*mat_similaritys[3]
        sorted_mat_distance, positive_indices = torch.sort(mat_distance + (-9999999.) * (1 - mat_similarity), dim=1,
                                                           descending=True)
        hard_p = sorted_mat_distance[:, 0]
        hard_p_indice = positive_indices[:, 0]
        sorted_mat_distance, negative_indices = torch.sort(mat_distance + (9999999.) * (mat_similarity), dim=1,
                                                           descending=False)
        hard_n = sorted_mat_distance[:, 0]
        hard_n_indice = negative_indices[:, 0]
        if (indice):
            return hard_p, hard_n, hard_p_indice, hard_n_indice
        return hard_p, hard_n

    def forward(self, emb, label):
        if self.normalize_feature:
            # equal to cosine similarity
            emb = F.normalize(emb)
        mat_dist = euclidean_dist(emb, emb)
        # mat_dist = cosine_dist(emb, emb)
        assert mat_dist.size(0) == mat_dist.size(1)
        N = mat_dist.size(0)
        mat_sim = label.expand(N, N).eq(label.expand(N, N).t()).float()
        dist_ap, dist_an = self._batch_hard(mat_dist, mat_sim)
        assert dist_an.size(0) == dist_ap.size(0)
        y = torch.ones_like(dist_ap)
        loss = self.margin_loss(dist_an, dist_ap, y)
        prec = (dist_an.data > dist_ap.data).sum() * 1. / y.size(0)
        return loss, prec

class SoftTripletLoss_vallia(nn.Module):

    def __init__(self, margin=None, normalize_feature=False):
        super(SoftTripletLoss_vallia, self).__init__()
        self.margin = margin
        self.normalize_feature = normalize_feature

    def _batch_hard(self, mat_distance, mat_similarity, clt_similarity, indice=False):

        clt_similarity_ = (1 - clt_similarity) * mat_similarity

        sorted_mat_distance_1, positive_indices_1 = torch.sort(mat_distance + (-9999999.) * (1 - clt_similarity), dim=1,
                                                           descending=True)
        hard_p_1 = sorted_mat_distance_1[:, 0]
        hard_p_indice_1 = positive_indices_1[:, 0]

        sorted_mat_distance_2, positive_indices_2 = torch.sort(mat_distance + (-9999999.) * (1 - clt_similarity_), dim=1,
                                                           descending=True)
        hard_p_2 = sorted_mat_distance_2[:, 0]
        hard_p_indice_2 = positive_indices_2[:, 0]

        mask = torch.where(hard_p_2 > 0, 1, 0)

        hard_p_2 = hard_p_2 * mask
        hard_p_indice_2 = hard_p_indice_2 * mask

        sorted_mat_distance, negative_indices = torch.sort(mat_distance + (9999999.) * (mat_similarity), dim=1,
                                                           descending=False)
        hard_n = sorted_mat_distance[:, 0]
        hard_n_indice = negative_indices[:, 0]

        hard_n_2 = hard_n * mask
        hard_n_indice = hard_n_indice * mask

        if (indice):
            return hard_p_1, hard_n, hard_p_2, hard_n_2
        return hard_p_1, hard_n, hard_p_2, hard_n_2

    def forward(self, emb1, emb2, label, clt_label):
        if self.normalize_feature:
            # equal to cosine similarity
            emb1 = F.normalize(emb1)
            emb2 = F.normalize(emb2)

        mat_dist = euclidean_dist(emb1, emb1)
        # mat_dist = cosine_dist(emb1, emb1)
        assert mat_dist.size(0) == mat_dist.size(1)
        N = mat_dist.size(0)

        mat_sim = label.expand(N, N).eq(label.expand(N, N).t()).float()

        clt_sim = clt_label.expand(N, N).eq(clt_label.expand(N, N).t()).float()

        a = torch.ones_like(label[:N//2])
        b = torch.zeros_like(label[:N//2])
        mask_c = torch.cat([a, b], dim=0).unsqueeze(0).expand(N//2, -1)
        mask_s = torch.cat([b, a], dim=0).unsqueeze(0).expand(N//2, -1)
        mask = torch.cat([mask_c, mask_s], dim=0)

        mat_sim = mat_sim * mask
        clt_sim = clt_sim * mask

        # dist_ap, dist_an, ap_idx, an_idx = self._batch_hard(mat_dist, mat_sim, clt_sim, indice=True)
        dist_ap, dist_an, dist_ap_, dist_an_ = self._batch_hard(mat_dist, mat_sim, clt_sim, indice=True)
        assert dist_an.size(0) == dist_ap.size(0)
        triple_dist = torch.stack((dist_ap, dist_an), dim=1)
        triple_dist = F.log_softmax(triple_dist, dim=1)
        triple_dist_ = torch.stack((dist_ap_, dist_an_), dim=1)
        triple_dist_ = F.log_softmax(triple_dist_, dim=1)
        if (self.margin is not None):
            loss = (- self.margin * triple_dist[:, 0] - (1 - self.margin) * triple_dist[:, 1]).mean()
            loss_ = (- self.margin * triple_dist_[:, 0] - (1 - self.margin) * triple_dist_[:, 1]).mean()
            loss = loss_ + loss
            return loss, None
