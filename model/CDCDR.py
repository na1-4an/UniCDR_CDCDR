import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
import random
import math

class BehaviorAggregator(nn.Module):
    def __init__(self, opt):
        super(BehaviorAggregator, self).__init__()
        self.opt = opt
        self.aggregator = opt["aggregator"]
        self.lambda_a = opt["lambda_a"]
        embedding_dim = opt["latent_dim"]
        dropout_rate = opt["dropout"]

        self.W_agg = nn.Linear(embedding_dim, embedding_dim, bias=False)
        if self.aggregator in ["user_attention"]:
            self.W_att = nn.Sequential(nn.Linear(embedding_dim, embedding_dim),
                                     nn.Tanh())
            self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else None

    def forward(self, id_emb, sequence_emb, score):
        out = id_emb
        if self.aggregator == "mean":
            out = self.mean_pooling(sequence_emb)
        elif self.aggregator == "user_attention":
            out = self.user_attention_pooling(id_emb, sequence_emb)
        elif self.aggregator == "item_similarity":
            out = self.item_similarity_pooling(sequence_emb, score)
        else:
            print("a wrong aggregater!!")
            exit(0)
        return self.lambda_a * id_emb + (1 - self.lambda_a) * out       # 6번 수식

    def user_attention_pooling(self, id_emb, sequence_emb):
        key = self.W_att(sequence_emb) # b x seq_len x attention_dim
        mask = sequence_emb.sum(dim=-1) == 0
        attention = torch.bmm(key, id_emb.unsqueeze(-1)).squeeze(-1) # b x seq_len
        attention = self.masked_softmax(attention, mask)
        if self.dropout is not None:
            attention = self.dropout(attention)
        output = torch.bmm(attention.unsqueeze(1), sequence_emb).squeeze(1)
        return self.W_agg(output)

    def mean_pooling(self, sequence_emb):
        mask = sequence_emb.sum(dim=-1) != 0
        mean = sequence_emb.sum(dim=1) / (mask.float().sum(dim=-1, keepdim=True) + 1.e-12)
        return self.W_agg(mean)

    def item_similarity_pooling(self, sequence_emb, score):
        if len(score.size()) != 2:
            score = score.view(score.size(0), -1)
        score = F.softmax(score, dim = -1)
        score = score.unsqueeze(-1)
        ans = (score * sequence_emb).sum(dim=1)
        return self.W_agg(ans)

    def masked_softmax(self, X, mask):
        # use the following softmax to avoid nans when a sequence is entirely masked
        X = X.masked_fill_(mask, 0)
        e_X = torch.exp(X)
        return e_X / (e_X.sum(dim=1, keepdim=True) + 1.e-12)
    
def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)
## Edit from DreamRec
def linear_beta_schedule(timesteps, beta_start, beta_end):
    beta_start = beta_start
    beta_end = beta_end
    return torch.linspace(beta_start, beta_end, timesteps)

## Edit from DreamRec
def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)

## Edit from DreamRec
def exp_beta_schedule(timesteps, beta_min=0.1, beta_max=10):
    x = torch.linspace(1, 2 * timesteps + 1, timesteps)
    betas = 1 - torch.exp(- beta_min / timesteps - x * 0.5 * (beta_max - beta_min) / (timesteps * timesteps))
    return betas

## Edit from DreamRec
def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings 
    
class CDCDR(nn.Module):
    def __init__(self, opt):
        super(CDCDR, self).__init__()
        self.opt=opt

        self.specific_user_emb_list = []
        self.specific_item_emb_list = []
        self.agg_list = []

        self.user_index_list = []
        self.item_index_list = []
        self.dis_list = []

        if "item" in opt["task"]:
            self.share_user_emb_list = []

        for i in range(self.opt["num_domains"]):
            self.agg_list.append(BehaviorAggregator(opt))   # 각 도메인마다 aggregator 생성
            self.dis_list.append(nn.Bilinear(opt["latent_dim"], opt["latent_dim"], 1))  # 각 도메인마다 discriminator 생성

            self.specific_user_emb_list.append(nn.Embedding(opt["user_max"][i], opt["latent_dim"]))  # 도메인별 specific user embedding 생성
            self.specific_item_emb_list.append(nn.Embedding(opt["item_max"][i] + 1, opt["latent_dim"], padding_idx=0))  # 도메인별 specific item embedding 생성

            if "item" in opt["task"]:
                self.share_user_emb_list.append(nn.Embedding(opt["user_max"][i], opt["latent_dim"]))

            self.user_index_list.append(torch.arange(0, opt["user_max"][i], 1))
            self.item_index_list.append(torch.arange(0, opt["item_max"][i] + 1, 1))


        # the last shared module
        self.agg_list.append(BehaviorAggregator(opt))

        self.specific_user_emb_list = nn.ModuleList(self.specific_user_emb_list)
        self.specific_item_emb_list = nn.ModuleList(self.specific_item_emb_list)
        self.agg_list = nn.ModuleList(self.agg_list)
        self.dis_list = nn.ModuleList(self.dis_list)
        if "item" in opt["task"]:
            self.share_user_emb_list = nn.ModuleList(self.share_user_emb_list)


        self.criterion = nn.BCEWithLogitsLoss()

        if opt["task"] == "dual-user-intra":
            self.share_user_embedding = nn.Embedding(max(opt["user_max"]), opt["latent_dim"])
        if opt["task"] == "multi-user-intra":
            self.share_user_embedding = nn.Embedding(max(opt["user_max"]), opt["latent_dim"])
        elif opt["task"] == "multi-item-intra":
            self.share_item_embedding = nn.Embedding(max(opt["item_max"]) + 1, opt["latent_dim"])
        elif opt["task"] == "dual-user-inter":
            self.share_user_embedding = nn.Embedding(opt["shared_user"], opt["latent_dim"])
            self.share_user_embedding_A = nn.Embedding(opt["user_max"][0], opt["latent_dim"])
            self.share_user_embedding_B = nn.Embedding(opt["user_max"][1], opt["latent_dim"])
            self.share_user_index = torch.arange(0, opt["shared_user"], 1)

        

        if "multi" in opt["task"]:
            self.warmup = 1
        else:
            self.warmup = 0

        if self.opt["cuda"]:
            self.user_index_list = [l.cuda() for l in self.user_index_list]
            self.item_index_list = [l.cuda() for l in self.item_index_list]
            if opt["task"] == "dual-user-inter":
                self.share_user_index = self.share_user_index.cuda()

            self.criterion.cuda()

        self.con_item_emb_list = [0] * (self.opt["num_domains"] + 1)

        ################################################ CDCDR 부분 추가 ################################################
        self.dropout = opt["dropout"]
        self.timesteps = opt["timestep"]
        
        self.embedding_size = opt["latent_dim"]
        self.total_num_users = max(opt["user_max"])
        self.total_num_items = max(opt["item_max"]) + 1
        self.aggregator = opt["aggregator_cd"]
        if self.aggregator not in ["mean", "user_attention", "self_attention", "transformer"]:
            raise ValueError(
                "aggregator must be mean, user_attention, self_attention or transformer"
            )
        self.n_heads = opt["n_heads"]
        # Transformer
        if self.aggregator == "transformer":
            #self.position_embedding = nn.Embedding(config["history_len"], self.embedding_size)
            self.transformer_layer = nn.TransformerEncoderLayer(
                d_model=self.embedding_size,
                nhead=self.n_heads,
                #dim_feedforward=self.embedding_size * 4,
                dim_feedforward=self.embedding_size,
                dropout=self.dropout,
                activation='gelu',
                batch_first=True
            )
        
        # user embedding matrix
        self.user_emb = nn.Embedding(self.total_num_users, self.embedding_size)
        # item embedding matrix
        self.item_emb = nn.Embedding(self.total_num_items, self.embedding_size, padding_idx=0)
        ## Edit from DreamRec
        self.none_embedding = nn.Embedding(
            num_embeddings=1,
            embedding_dim=self.embedding_size,
        )

        # Domain condition generator
        self.domain_emb = nn.Embedding(2, embedding_dim=self.embedding_size)
        self.domain_attn = nn.MultiheadAttention(
            embed_dim=self.embedding_size,
            num_heads=self.n_heads,
            batch_first=True
        )
        self.gate_proj = nn.Linear(2 * self.embedding_size, self.embedding_size)

        # feature space mapping matrix of user and item
        self.UI_map = nn.Linear(self.embedding_size, self.embedding_size, bias=False, )
        if self.aggregator in ["user_attention", "self_attention"]:
            self.W_k = nn.Sequential(
                nn.Linear(self.embedding_size, self.embedding_size), nn.Tanh()
            )
            if self.aggregator == "self_attention":
                self.W_q = nn.Linear(self.embedding_size, 1, bias=False)
        elif self.aggregator == "transformer":
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer=self.transformer_layer,
                num_layers=opt["n_layers"]
            )
            self.UI_map = nn.Identity()
            self.mean_pooling = opt["mean_pooling"]

        
        self.beta_sche = opt['beta_sche'] # exp, the schedule of beta sequence
        self.beta_start = 0.0001
        self.beta_end = 0.02
        if self.beta_sche == 'linear':
            self.betas = linear_beta_schedule(timesteps=self.timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif self.beta_sche == 'exp':
            self.betas = exp_beta_schedule(timesteps=self.timesteps)
        elif self.beta_sche =='cosine':
            self.betas = cosine_beta_schedule(timesteps=self.timesteps)
        elif self.beta_sche =='sqrt':
            self.betas = torch.tensor(betas_for_alpha_bar(self.timesteps, lambda t: 1-np.sqrt(t + 0.0001),)).float()

        # define alphas 
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)

        self.emb_dropout = nn.Dropout(self.dropout)
        layer_norm = opt['layer_norm']
        if layer_norm:
            self.ln_1 = nn.LayerNorm(self.embedding_size)
            self.ln_2 = nn.LayerNorm(self.embedding_size)
        else:
            self.ln_1 = nn.Identity()
            self.ln_2 = nn.Identity()

        self.step_mlp = nn.Sequential( # time vector mlp
            SinusoidalPositionEmbeddings(256),
            nn.Linear(256, self.embedding_size),
            nn.GELU(),
            nn.Linear(self.embedding_size, self.embedding_size),
        )
        self.aggregator = opt["aggregator_cd"]
        self.gamma = opt["gamma"]
        self.diffuser_type = opt["diffuser_type"]
        self.p = opt['uncon_p'] # 0.1, how much prob does train phase use unconditioned diffusion
        self.w = opt['uncon_w'] # 2, the weight of conditioned diffusion in inference phase
        self.linespace = 100

        indices = list(range(0, self.timesteps+1, self.linespace)) # [0,100,...,2000]
        self.sub_timesteps = len(indices)
        indices_now = [indices[i]-1 for i in range(len(indices))]
        indices_now[0] = 0
        self.alphas_cumprod_ddim = self.alphas_cumprod[indices_now]
        self.alphas_cumprod_ddim_prev = F.pad(self.alphas_cumprod_ddim[:-1], (1, 0), value=1.0)
        self.sqrt_recipm1_alphas_cumprod_ddim = torch.sqrt(1. / self.alphas_cumprod_ddim - 1)
        self.posterior_ddim_coef1 = torch.sqrt(self.alphas_cumprod_ddim_prev) - torch.sqrt(1.-self.alphas_cumprod_ddim_prev)/ self.sqrt_recipm1_alphas_cumprod_ddim
        self.posterior_ddim_coef2 = torch.sqrt(1.-self.alphas_cumprod_ddim_prev) / torch.sqrt(1. - self.alphas_cumprod_ddim)

        if self.diffuser_type =='mlp1':
            self.diffu_mlp = nn.Sequential( # diffusion mlp, in: x,c,t; out: x
                nn.Linear(self.embedding_size*3, self.embedding_size)
        )
        elif self.diffuser_type =='mlp2':
            self.diffu_mlp = nn.Sequential(
            nn.Linear(self.embedding_size * 3, self.embedding_size*2),
            nn.GELU(),
            nn.Linear(self.embedding_size*2, self.embedding_size)
        )


        self.device = torch.device("cuda" if self.opt["cuda"] else "cpu")


    def my_index_select(self, memory, index):
        tmp = list(index.size()) + [-1]
        index = index.view(-1)
        ans = torch.index_select(memory, 0, index)
        ans = ans.view(tmp)
        return ans

    def my_index_select_embedding(self, memory, index):
        tmp = list(index.size()) + [-1]
        index = index.view(-1)
        ans = memory(index)
        ans = ans.view(tmp)
        return ans

    def predict_dot(self, user_embedding, item_embedding):
        if len(item_embedding.size()) == 3:
            user_embedding = user_embedding.unsqueeze(1)
            user_embedding = user_embedding.repeat(1, item_embedding.size(1), 1)
        output = (user_embedding * item_embedding).sum(dim=-1)
        return output

    def item_embedding_select(self):
        for idx in range(self.opt["num_domains"]):
            self.con_item_emb_list[idx] = self.my_index_select_embedding(self.specific_item_emb_list[idx], self.item_index_list[idx])

        if "item" in self.opt["task"]:
            self.con_item_emb_list[-1] = self.my_index_select_embedding(self.share_item_embedding, self.item_index_list[-1])


    def gather_indexes(output, gather_index):
        """Gathers the vectors at the specific positions over a minibatch"""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)

    def get_UI_aggregation(self, user_e, history_item_e, history_len):
        r"""Get the combined vector of user and historically interacted items

        Args:
            user_e (torch.Tensor): User's feature vector, shape: [user_num, embedding_size]
            history_item_e (torch.Tensor): History item's feature vector,
                shape: [user_num, max_history_len, embedding_size]
            history_len (torch.Tensor): User's history length, shape: [user_num]

        Returns:
            torch.Tensor: Combined vector of user and item sequences, shape: [user_num, embedding_size]
        """
        if self.aggregator == "mean":
            pos_item_sum = history_item_e.sum(dim=1)
            # [user_num, embedding_size]
            out = pos_item_sum / (history_len + 1.e-10).unsqueeze(1)
        elif self.aggregator in ["user_attention", "self_attention"]: #residual？
            mask = (torch.abs(history_item_e).sum(dim=-1) > 1e-8).int()
            history_item_e = self.ln_1(history_item_e) # [user_num, max_history_len, embedding_size]
            key = self.W_k(history_item_e)
            if self.aggregator == "user_attention":
                attention = torch.matmul(key, user_e.unsqueeze(2)).squeeze(2) # [user_num, max_history_len]
            elif self.aggregator == "self_attention":
                attention = self.W_q(key).squeeze(2)
            attention_stable = attention - attention.max(dim=1, keepdim=True).values
            e_attention = torch.exp(attention_stable)
            e_attention = e_attention * mask

            attention_weight = e_attention / (e_attention.sum(dim=1, keepdim=True) + 1.0e-10)
            out = torch.matmul(attention_weight.unsqueeze(1), history_item_e).squeeze(1)
            #out = self.ln_2(out) #TODO:在后面加LN
        elif self.aggregator == "transformer":
            mask = torch.abs(history_item_e).sum(dim=-1) < 1e-8  # 填充位置为True
            fully_padded = mask.all(dim=1)
            mask[fully_padded, 0] = False
            transformer_input = history_item_e
            """
            # 生成位置编码
            positions = torch.arange(history_item_e.size(1), device=self.device).expand(history_item_e.size(0), -1)
            pos_embedding = self.position_embedding(positions)
            
            # 添加位置编码并应用Transformer
            transformer_input = transformer_input + pos_embedding
            """
            transformer_input = self.ln_1(transformer_input)
            transformer_input = self.emb_dropout(transformer_input)
            transformer_output = self.transformer_encoder(
                transformer_input,
                src_key_padding_mask=mask
            )
            if self.mean_pooling:
                # 生成有效位置mask并计算均值
                mask = ~mask.unsqueeze(-1)  # 有效位置为True [B, L, 1]
                masked_output = transformer_output * mask.float()       # 将padding位置置零
                sum_output = masked_output.sum(dim=1)                   # 按序列维度求和 [B, D]
                valid_length = history_len.unsqueeze(1).float()         # 有效序列长度 [B, 1]
                out = sum_output / (valid_length + 1e-10)               # 平均池化
            else:
                # 找到每个序列中最后一个True的位置（即最后一个有效项的位置）
                last_valid_pos = (mask.size(1) - 1) - mask.flip(dims=[1]).int().argmin(dim=1)  # [batch_size]
                # 处理全为True的情况（无有效项）
                last_valid_pos[mask.all(dim=1)] = 0
                out = self.gather_indexes(transformer_output, last_valid_pos)
        # Combined vector of user and item sequences
        out = self.UI_map(out)
        UI_aggregation_e = self.gamma * user_e + (1 - self.gamma) * out #simplex也是out的绝对值0.5，user的绝对值0.0294，试试g=0试试
        #UI_aggregation_e = self.ln_2(UI_aggregation_e)
        return UI_aggregation_e

    def get_user_representation(self, user, history_item, history_len):
        """
        计算用户聚合表征 UI_aggregation_e。
        
        Args:
            user: [B]
            history_item: [B, L]
            history_len: [B]
        
        Returns:
            UI_aggregation_e: [B, D]
        """
        user_e = self.user_emb(user)  # [B, D]
        history_item_e = self.item_emb(history_item)  # [B, L, D]
        UI_aggregation_e = self.get_UI_aggregation(user_e, history_item_e, history_len)  # [B, D]
        return UI_aggregation_e
    
    def domain_condition_generator(self, UI_aggregation_e, domain):
        """
        使用可学习的 domain embedding 作为 Q，UI_aggregation_e 作为 K=V，
        执行 batch-first MultiheadAttention。
        
        Args:
            UI_aggregation_e: [B, D]
            domain: [B,]  (e.g., 0 or 1)
        
        Returns:
            [B, D] — 注意力输出
        """
        """if 1:
            output = UI_aggregation_e.unsqueeze(1) * domain  # [B, 1, D]
        else:"""
        if 1:
            Q = self.domain_emb(domain).unsqueeze(1)      # [B, 1, D]
            K = V = UI_aggregation_e.unsqueeze(1)         # [B, 1, D]
            output, _ = self.domain_attn(Q, K, V)         # [B, 1, D]
        return output.squeeze(1)                      # [B, D]

    # pertube_item, pertube
    def q_sample(self, x_start, t, noise=None): # add noise to x_start according to a series of timestamp t
        # print(self.betas)
        if noise is None:
            noise = torch.randn_like(x_start)
            #noise = torch.randn_like(x_start) / 100
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape) 
        sqrt_one_minus_alphas_cumprod_t = extract(      # # 노이즈 가중치 루트(1-알파 누적곱) (수식 5번)
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def add_uncon(self, h): # 조건을 받았을 때의 예측과 조건이 없을 때의 예측을 모두 학습하도록 하여, 추론 시 조건의 영향을 증폭시켜 더 나은 결과를 얻을 수 있게 하는 것
        B, D = h.shape[0], h.shape[1]
        mask1d = (torch.sign(torch.rand(B) - self.p) + 1) / 2
        maske1d = mask1d.view(B, 1)
        mask = torch.cat([maske1d] * D, dim=1)
        device = h.device
        mask = mask.to(device)  

        h = h * mask + self.none_embedding(torch.tensor([0], device = device)) * (1-mask)
        return h
    
    def denoise_step(self, x, h, step):
        t = self.step_mlp(step)
        res = self.diffu_mlp(torch.cat((x, h, t), dim=1))
        return res
    
    def denoise_uncon(self, x, step): # with out condition
        h = self.none_embedding(torch.tensor([0], device = self.device))
        h = torch.cat([h.view(1, self.embedding_size)]*x.shape[0], dim=0)

        t = self.step_mlp(step)

        res = self.diffu_mlp(torch.cat((x, h, t), dim=1))   
        return res
    
    def run_diffusion_process(self, target_item_emb, condition_emb):
        """
        执行扩散模型的前向加噪与去噪预测。
        
        Args:
            target_item_emb: x_start, [B, D]
            condition_emb: h (condition), [B, D]
        
        Returns:
            x_start: 原始目标嵌入 [B, D]
            predicted_x: 模型预测的去噪结果 [B, D]
        """
        B = target_item_emb.shape[0]
        n = torch.randint(0, self.timesteps, (B,), device=self.device).long()  # [B]    # 타임 스텝 랜덤 샘플링
        noise = torch.randn_like(target_item_emb)  # [B, D]
        
        # 加噪
        x_noisy = self.q_sample(x_start=target_item_emb, t=n, noise=noise)  # [B, D] # 순방향으로 noise 만드는 과정
        
        # 条件注入（如 DreamRec 中的 unconditional mixing）
        h = self.add_uncon(condition_emb)  # [B, D]
        
        # 去噪预测
        predicted_x = self.denoise_step(x=x_noisy, h=h, step=n)  # [B, D]   # h는 condition
        
        return target_item_emb, predicted_x
    
        # DreamRec_backbone i_sample

    @torch.no_grad()
    def i_sample(self, model_forward, model_forward_uncon, x, h, t, t_index):
        # cf guidance

        x_start = (1 + self.w) * model_forward(x, h, t) - self.w * model_forward_uncon(x, t) 
        
        x_t = x 
        model_mean = (
            self.posterior_ddim_coef1[t_index] * x_start +
            self.posterior_ddim_coef2[t_index] * x_t
        )

        return model_mean 
        
    # DreamRec_backbone sample_from_noise
    @torch.no_grad()
    def sample_from_noise(self, model_forward, model_forward_uncon, h):

        x = torch.randn_like(h)

        #for n in reversed(range(0, self.timesteps, self.linespace)):
        for n in reversed(range(self.sub_timesteps)):
            step = torch.full((h.shape[0], ), n*self.linespace, device=h.device, dtype=torch.long)
            x = self.i_sample(model_forward, model_forward_uncon, x, h, step, n)

        return x