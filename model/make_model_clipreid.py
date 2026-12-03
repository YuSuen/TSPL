import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
_tokenizer = _Tokenizer()
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from collections import OrderedDict
from model.clip.model import Transformer

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)
        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, cfg):
        super(build_transformer, self).__init__()
        self.model_name = cfg.MODEL.NAME
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.camera_num = camera_num
        self.view_num = view_num
        self.sie_coe = cfg.MODEL.SIE_COE   

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.classifier_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        self.h_resolution = int((cfg.INPUT.SIZE_TRAIN[0]-16)//cfg.MODEL.STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT.SIZE_TRAIN[1]-16)//cfg.MODEL.STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL.STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual

        if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num * view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_CAMERA:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(view_num))

        dataset_name = cfg.DATASETS.NAMES
        self.prompt_learner = PromptLearner(num_classes, dataset_name, clip_model.dtype, clip_model.token_embedding)
        self.text_encoder = TextEncoder(clip_model)

    def forward(self, x = None, label=None, get_image = False, get_text = False, cam_label= None, view_label=None):
        if get_text == True:
            prompts = self.prompt_learner(label)
            text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
            return text_features

        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x) 
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16':
                return image_features_proj[:,0]
        
        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x) 
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1) 
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1) 
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            if cam_label != None and view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
            elif cam_label != None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label]
            elif view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[view_label]
            else:
                cv_embed = None
            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed) 
            img_feature_last = image_features_last[:,0]
            img_feature = image_features[:,0]
            img_feature_proj = image_features_proj[:,0]

        feat = self.bottleneck(img_feature) 
        feat_proj = self.bottleneck_proj(img_feature_proj) 
        
        if self.training:
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)
            return [cls_score, cls_score_proj], [img_feature_last, img_feature, img_feature_proj], img_feature_proj

        else:
            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                return torch.cat([feat, feat_proj], dim=1)
            else:
                return torch.cat([img_feature, img_feature_proj], dim=1)


    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))

class build_transformer_cc(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, clothes_num, cfg):
        super(build_transformer_cc, self).__init__()
        self.model_name = cfg.MODEL.NAME
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        if self.model_name == 'ViT-B-16' or self.model_name == 'ViT-B-32':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.clothes_num = clothes_num
        self.camera_num = camera_num
        self.view_num = view_num
        self.sie_coe = cfg.MODEL.SIE_COE


        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.classifier_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        self.h_resolution = int((cfg.INPUT.SIZE_TRAIN[0] - 16) // cfg.MODEL.STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT.SIZE_TRAIN[1] - 16) // cfg.MODEL.STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL.STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual

        if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num * view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_CAMERA:
            # self.cv_embed = nn.Parameter(torch.zeros(camera_num, self.in_planes))
            # trunc_normal_(self.cv_embed, std=.02)
            # print('camera number is : {}'.format(camera_num))
            self.cam_embed = nn.Parameter(torch.zeros(camera_num, self.in_planes))
            trunc_normal_(self.cam_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(view_num))

        dataset_name = cfg.DATASETS.NAMES

        self.prompt_learner = PromptLearner(self.num_classes, self.clothes_num, dataset_name, clip_model.dtype, clip_model.token_embedding)
        self.text_encoder = TextEncoder(clip_model)
        self.task_embed = TaskIndicator(vocab_size=clip_model.vocab_size, transformer_width=512, embed_dim=self.in_planes, clip_model=clip_model)

    def forward(self, x=None, label=None, get_image=False, get_text=False, cam_label=None, view_label=None, clt_label=None, task_input='SC', index=None):
        if get_text == True:
            prompts = self.prompt_learner(label, clt_label, task_input, index)
            tokenized_prompts = self.prompt_learner.tokenized_prompts
            text_features = self.text_encoder(prompts, tokenized_prompts)
            return text_features

        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16' or self.model_name == 'ViT-B-32':
                return image_features_proj[:, 0]

        if self.model_name == 'RN50':
            if cam_label != None and view_label != None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
            elif cam_label != None:
                # cv_embed = self.sie_coe * self.cv_embed[cam_label]
                cam_embed = self.sie_coe * self.cam_embed[cam_label]
                task_embed = self.task_embed(x, task_input)
            elif view_label != None:
                cv_embed = self.sie_coe * self.cv_embed[view_label]
            else:
                cv_embed = self.task_embed(x, task_input)

            image_features_last, image_features, image_features_proj = self.image_encoder(x, task_embed, cam_embed)
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(
                x.shape[0], -1)
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16' or self.model_name == 'ViT-B-32':
            if cam_label != None and view_label != None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
                pass
            elif cam_label != None:
                cam_embed = self.sie_coe * self.cam_embed[cam_label]
                task_embed = self.task_embed(x, task_input)
            elif view_label != None:
                pass
            else:
                cam_embed = None
                task_embed = self.task_embed(x, task_input)

            image_features_last, image_features, image_features_proj = self.image_encoder(x, task_embed, cam_embed)  # x11, x12, xproj

            img_feature_last = image_features_last[:, 0]
            img_feature = image_features[:, 0]
            img_feature_proj = image_features_proj[:, 0]

        feat = self.bottleneck(img_feature) # BatchNorm
        feat_proj = self.bottleneck_proj(img_feature_proj)

        if self.training:
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)

            return [cls_score, cls_score_proj], [img_feature_last, img_feature, img_feature_proj], img_feature_proj

        else:
            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                return torch.cat([feat, feat_proj], dim=1)
            else:
                return torch.cat([img_feature, img_feature_proj], dim=1)

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))

def make_model(cfg, num_class, clothes_num, camera_num, view_num):
    if cfg.DATASETS.NAMES in ['ltcc', 'prcc', 'vcclothes', 'vcclothes_cc', 'vcclothes_sc', 'last', 'deepchange', 'market1501','msmt17']:
        model = build_transformer_cc(num_class, camera_num, view_num, clothes_num, cfg)
    else:
        model = build_transformer(num_class, camera_num, view_num, cfg)
    return model

from .clip import clip
def load_clip_to_cpu(backbone_name, h_resolution, w_resolution, vision_stride_size):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)

    return model

class TaskIndicator(nn.Module):
    def __init__(self, vocab_size=49408, transformer_width=512, embed_dim=1024, clip_model=None):
        super().__init__()
        self.context_length = 77
        task_cc = "The task is clothes changed X X X X."
        task_sc = "The task is clothes unchanged X X X X."
        task_xx = "The task is clothes unknown X X X X."

        # use given words to initialize context vectors
        self.cc_tokenized = clip.tokenize(task_cc).cuda()
        self.sc_tokenized = clip.tokenize(task_sc).cuda()
        self.xx_tokenized = clip.tokenize(task_xx).cuda()

        self.task_encoder = Transformer(transformer_width, 2, 8, self.build_attention_mask())
        self.task_ln = nn.LayerNorm(transformer_width)

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(self.vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.task_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

        self.dtype = clip_model.dtype
        self.initialize_parameters()

        n_cls_ctx = 4
        task_vectors = torch.empty(2, n_cls_ctx, transformer_width, dtype=clip_model.dtype)
        nn.init.normal_(task_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(task_vectors)

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        proj_std = (self.task_encoder.width ** -0.5) * ((2 * self.task_encoder.layers) ** -0.5)
        attn_std = self.task_encoder.width ** -0.5
        fc_std = (2 * self.task_encoder.width) ** -0.5
        for block in self.task_encoder.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.task_projection is not None:
            nn.init.normal_(self.task_projection, std=self.task_encoder.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def forward(self, x, task_input='SC'):

        bs = x.size(0) # N, B, E
        if self.training:
            task_cc = self.cc_tokenized.expand(bs // 2, -1)
            task_sc = self.sc_tokenized.expand(bs // 2, -1)
            task_tokenized = torch.cat([task_cc, task_sc], dim=0)
            task_ctx_cc = self.cls_ctx[0].expand(bs // 2, -1, -1)
            task_ctx_sc = self.cls_ctx[1].expand(bs // 2, -1, -1)
            task_ctx = torch.cat([task_ctx_cc, task_ctx_sc], dim=0)

        else:
            if task_input==None:
                raise KeyError("TASK IS NONE!:")                   
            elif task_input=='CC':
                task_tokenized = self.cc_tokenized.expand(bs, -1)  # cc
                task_ctx = self.cls_ctx[0].expand(bs, -1, -1)
            elif task_input=='SC':
                task_tokenized = self.sc_tokenized.expand(bs, -1)  # sc
                task_ctx = self.cls_ctx[1].expand(bs, -1, -1)
            elif task_input=='GEN':
                task_tokenized = self.xx_tokenized.expand(bs, -1)  # gen
                task_ctx = self.cls_ctx[1].expand(bs, -1, -1)
            else:
                raise KeyError("Unknown Task:", task_input)

        task_embed = self.token_embedding(task_tokenized.cuda()).type(self.dtype)

        pre = task_embed[:, :5 + 1, :]
        if task_input == 'GEN':
            Zero = torch.zeros(task_embed.size(0), 1, task_embed.size(2)).cuda()
            pre[:, -1:, :] = Zero
        suf = task_embed[:, 5 + 1 + 4:, :]
        task_embed = torch.cat([pre, task_ctx, suf], dim=1)

        task_embed = task_embed + self.positional_embedding.type(self.dtype)
        task_embed = task_embed.permute(1, 0, 2)
        task_embed = self.task_encoder(task_embed)
        task_embed = task_embed.permute(1, 0, 2)
        task_embed = self.task_ln(task_embed).type(self.dtype)
        task_embed = task_embed[torch.arange(task_embed.shape[0]), task_tokenized.argmax(dim=-1)] @ self.task_projection # task feature

        return task_embed


class PromptLearner(nn.Module):
    def __init__(self, num_class, clt_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        # self.token_embedding = token_embedding
        # self.dtype = dtype

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors) # pid

        clt_vectors = torch.empty(clt_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(clt_vectors, std=0.02)
        self.clt_ctx = nn.Parameter(clt_vectors) # cid

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx * 2:, :])  # CLS, EOS
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label, clt_label, task_input=None, index=None):

        if task_input == None:
            b = label.shape[0]
            prefix = self.token_prefix.expand(b, -1, -1)
            suffix = self.token_suffix.expand(b, -1, -1)
            clt_ctx = self.clt_ctx[clt_label]
            cls_ctx = self.cls_ctx[label]
        else:
            if task_input=="CC":
                b = label.shape[0]
                prefix = self.token_prefix.expand(b, -1, -1)
                suffix = self.token_suffix.expand(b, -1, -1)
                clt_ctx = torch.zeros_like(self.clt_ctx[clt_label]) # mask
                cls_ctx = self.cls_ctx[label]
            elif task_input=="SC":
                b = label.shape[0]
                prefix = self.token_prefix.expand(b, -1, -1)
                suffix = self.token_suffix.expand(b, -1, -1)
                clt_ctx = self.clt_ctx[clt_label]
                cls_ctx = self.cls_ctx[label]
            else:
                raise KeyError

        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                clt_ctx,
                cls_ctx, # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )

        return prompts