from dataclasses import dataclass, field

@dataclass
class RunConfig:

    # task_selection: list = field(default_factory=lambda: ['img_rec', 'img_cls', 'vqa', 'txt_rec', 'txt_cls', 'vid_cls'])
    # sample_task_probs: list = field(default_factory=lambda: [0.103, 0.034, 0.632, 0.127, 0.042, 0.063]) # [0.15, 0.05, 0.3, 0.15, 0.05, 0.3]

    # 3-task setup: 6-task probs renormalized over (vqa, txt_cls, vid_cls) = (0.632, 0.042, 0.063) / 0.737
    task_selection: list = field(default_factory=lambda: ['vqa', 'txt_cls', 'vid_cls'])
    sample_task_probs: list = field(default_factory=lambda: [0.858, 0.057, 0.085])


    # task_selection: list = field(default_factory=lambda: ['vqa'])
    # sample_task_probs: list = field(default_factory=lambda: [1.0])

    train_batch_size: int = 64
    test_batch_size: int = 64

    steps_per_epoch: int = 1000

    eval_steps: int = 1000
    eval_batches: int = 100

    num_epochs: int = 60

    vocab_size: int = 30522
    # task_output_dims: list = field(init=False) 

    snr_dB: float = 15.0
    fading: str = 'none'  # options: 'none', 'rayleigh', 'rician'
    rician_k: float = 3.0 

    # Training switches (defaults reproduce the original moe_248M run).
    # channel_curriculum=False trains (and evaluates) at the fixed snr_dB and fading above.
    channel_curriculum: bool = True
    # freeze_embedders=True freezes every BERT and ViT layer (kept in eval mode); the
    # projections after them and the MOSEI feature projectors stay trainable.
    freeze_embedders: bool = False
    seed: int = -1                # < 0: no fixed seed
    eval_every: int = 5           # epochs between evaluations
    data_dir: str = './data'
    ckpt_dir: str = './checkpoints'
    ckpt_name: str = 'moe_60M_fixedconfig'
    interim_ckpt_dir: str = ''    # if set, a checkpoint is saved there at every evaluation
    init_checkpoint: str = ''     # if set, start from this state dict (fine-tuning)
    init_strict: bool = True      # False: load only matching tensors (new modules start fresh)
    lr: float = 1e-4              # peak AdamW learning rate
    warmup_frac: float = 0.1      # linear warmup over this fraction of all steps, then cosine decay
    min_lr_ratio: float = 0.5     # cosine decays to min_lr_ratio * lr

    def __post_init__(self):
        pass 


@dataclass
class ModelConfig:
    d_model: int = 768
    n_layers: int = 4
    n_modalities: int = 3
    active_modalities: list = field(default_factory=lambda: ['text', 'vision', 'audio']) # modality indexes do matter here
    multi_task: bool = True

    task_output_dims: dict[str, int] = field(default_factory=lambda: {
        'img_cls': 10,  # img_cls
        'img_rec': None,  # img_rec (handled by reconstruction head)
        'txt_cls': 2,  # txt_cls
        'txt_rec': 30522,  # txt_rec
        'vqa': 3129,  # vqa (assuming 3129 possible answers)
        'vid_cls': 2,  # vid_cls (binary sentiment)
    })

    task_query_lens: dict[str, int] = field(default_factory=lambda: {
        'img_cls':  4,                 # small pooling set; cross-attn does the "CLS" job
        'txt_cls':  4,                 # same — no need to match text seq len anymore
        'vqa':      4,
        'vid_cls':  4,
        'img_rec':  196,   # must match target patch count exactly
        'txt_rec':  512,      # must match target token count exactly
    })

    # global dropout for the whole model 
    dropout: float = 0.1

    channel_router_dims: list = field(default_factory=lambda: []) 
    # Real channel dims per token of the channel experts (k_j = dim / 2 complex symbols).
    # Empty -> [d/8, d/6, d/4, d/2] = [96, 128, 192, 384] for d_model=768 (moe_248M).
    channel_dims: list = field(default_factory=lambda: [])
    n_tasks: int = 3

    max_seq_len: int = 512

    # Peak-to-peak pixel range for the img_rec PSNR. The ViT processor maps pixels to [-1, 1]
    # (mean 0.5, std 0.5), so 2.0 is the correct value; 1.0 (old default) reports PSNR 6.02 dB too low.
    max_pixel_val: float = 1.0

    # img_rec from an intermediate ViT layer: 0 = last layer (as before); l > 0 = output of ViT block l (frozen),
    # with its own projection, and only blocks 1..l are run for img_rec requests.
    img_rec_vit_layer: int = 0
    # img_rec head: 0 = one Linear per token (as before); h > 0 = MLP Linear(d, h) -> GELU -> Linear(h, 3*P*P)
    img_rec_head_hidden: int = 0

    # image size
    img_size: int = 224
    patch_size: int = 16

    #--- Semantic encoder: Attention
    attn_n_heads: int = 12
    attn_head_dim: int = 64          # d_model = n_heads * head_dim

    # legacy only
    # attn_topk: int = 2          # routed heads active per token
    # attn_shared_heads: int = 2   # always-on shared heads
    # attn_router_dropout: float = 0.1

    # legacy only
    # msoe_modality_blk_hidden: int = 2 * d_model
    # msoe_topk: int = 1
    # msoe_n_experts: int = 4
    # mtoe_expert_hidden: int = 4 * d_model
    # crossmodal_threshold: float = 0.5
    # mtoe_dropout: float = 0.1

    # Heterogeneous FFN MoE (HeteroMoEFFN)
    hmoe_expert_hiddens: list = field(default_factory=list)
    hmoe_topk: int = 2


    # Naive hannel encoder/decoder
    channel_hidden: int = 0
    transmit_dim: int = 0

    # Semantic decoder 
    n_heads_decoder: int = 12
    n_layers_decoder: int = 8

    router_entropy_weight: float = 1.0

    channel_para_multiply: float = 2.0   # per channel expert param budget = mult * d_model^2 (was 6.0)

    # Loss weights
    # se_attn_lb_weight: float = 1.0 # set to 0.0 to remove from total loss
    # se_ffn_mod_lb_weight: float = 1.0
    # se_ffn_compute_weight: float = 1.0
    # se_ffn_align_weight: float = 20.0

    # simple MoE aux loss weights
    se_ffn_lb_weight: float = 1.0   # HeteroMoEFFN load balancing (Switch-style; ~1.0 when balanced)
    ce_router_lb_weight : float = 1.0


    # Final loss weights for each task
    img_rec_loss_weight: float = 1.0
    img_cls_loss_weight: float = 1.0
    vqa_loss_weight: float = 1.0
    txt_rec_loss_weight: float = 1.0
    txt_cls_loss_weight: float = 1.0
    spc_loss_weight: float = 1.0


    # smola_alpha_init: float = 1.0
    # smola_router_eps: float = 1e-6

    def __post_init__(self):
        self.channel_hidden = self.d_model * 4
        self.transmit_dim = self.d_model // 2
        if not self.hmoe_expert_hiddens:
            # ~2/3 of [d/2, d, 2d, 4d]; for d_model=768 -> [256, 512, 1024, 2048]
            self.hmoe_expert_hiddens = [self.d_model // 3, 2 * self.d_model // 3, 4 * self.d_model // 3, 8 * self.d_model // 3]
            
        if self.channel_dims:
            self.channel_router_dims = list(self.channel_dims)
        else:
            self.channel_router_dims = [self.d_model // 8, self.d_model // 6, self.d_model // 4, self.d_model // 2]
        # self.channel_router_dims = [self.d_model // 2]
