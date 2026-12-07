"""Model construction, input transforms and the GenD training objective."""
import io

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

EFFICIENT = "efficientnet_b0"
XCEPTION = "xception"
GEND = "gend_clip"
GEND_REPO = "yermandy/GenD_CLIP_L_14"
GEND_REVISION = "891ce014a0308386c4d7d25b3dcf436a22db5504"
ARCHITECTURES = (EFFICIENT, XCEPTION, GEND)


class ClipFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel

        config = CLIPVisionConfig(
            hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
            num_attention_heads=16, image_size=224, patch_size=14,
            projection_dim=768, hidden_act="quick_gelu",
        )
        self.vision_model = CLIPVisionModel(config).vision_model
        # The release stores this projection but computes logits from the pooled token.
        self.visual_projection = nn.Linear(1024, 768, bias=False)

    def forward(self, pixels):
        return self.vision_model(pixels).pooler_output


class GenDClip(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = ClipFeatures()
        self.model = nn.Module()
        self.model.linear = nn.Linear(1024, 2)

    def forward(self, pixels):
        embeddings = F.normalize(self.feature_extractor(pixels).float(), dim=1)
        return self.model.linear(embeddings), embeddings


def build_model(architecture, pretrained=True):
    if architecture == EFFICIENT:
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model
    if architecture == XCEPTION:
        import timm

        return timm.create_model("legacy_xception.tf_in1k", pretrained=pretrained, num_classes=1)
    if architecture != GEND:
        raise ValueError(f"Unknown model: {architecture}")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    checkpoint = hf_hub_download(GEND_REPO, "model.safetensors", revision=GEND_REVISION)
    with torch.device("meta"):
        model = GenDClip()
    model.load_state_dict(load_file(checkpoint), strict=True, assign=True)
    # Transformers makes position_ids a non-persistent buffer.
    embeddings = model.feature_extractor.vision_model.embeddings
    positions = torch.arange(embeddings.num_positions).expand((1, -1))
    embeddings.register_buffer("position_ids", positions, persistent=False)
    return model


def trainable_modules(model, architecture, epoch, frozen=False):
    model.requires_grad_(False)
    model.eval()
    if architecture == GEND:
        selected = [model.model]
        selected.extend(module for module in model.modules() if isinstance(module, nn.LayerNorm))
    elif architecture == EFFICIENT:
        selected = [model.classifier]
        if epoch >= 3 and not frozen:
            selected.extend([model.features[-2], model.features[-1]])
    else:
        selected = [model.fc]
        if epoch >= 3 and not frozen:
            selected.extend([model.block12, model.conv3, model.bn3, model.conv4, model.bn4])
    for module in selected:
        module.requires_grad_(True)
        module.train()


def gend_loss(logits, embeddings, labels, class_weights=None):
    classification = F.cross_entropy(logits.float(), labels, weight=class_weights)
    if len(labels) < 2:
        return classification
    first, second = torch.triu_indices(len(labels), len(labels), offset=1, device=labels.device)
    distances = (embeddings[first] - embeddings[second]).square().sum(dim=1)
    same_label = labels[first] == labels[second]
    alignment = distances[same_label].mean() if same_label.any() else distances.new_zeros(())
    uniformity = (-2 * distances).exp().mean().clamp_min(1e-6).log()
    return classification + 0.1 * alignment + 0.5 * uniformity


def probabilities(model, architecture, pixels):
    predictions = model(pixels)
    if architecture == GEND:
        return predictions[0].float().softmax(dim=1)[:, 1]
    return predictions.squeeze(1).float().sigmoid()


def jpeg_augmentation(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(torch.randint(65, 93, ()).item()))
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB")


def image_transform(architecture, augment=False):
    if architecture == EFFICIENT:
        size, mean, std = 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        interpolation = T.InterpolationMode.BICUBIC
    elif architecture == XCEPTION:
        size, mean, std = 299, (0.5,) * 3, (0.5,) * 3
        interpolation = T.InterpolationMode.BICUBIC
    elif architecture == GEND:
        size = 224
        mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        interpolation = T.InterpolationMode.BICUBIC
    else:
        raise ValueError(f"Unknown model: {architecture}")
    steps = [T.Resize((size, size), interpolation=interpolation)]
    if augment:
        steps.extend([
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.15, 0.15, 0.12, 0.02)], p=0.6),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.2, 1.0))], p=0.15),
            T.RandomApply([T.Lambda(jpeg_augmentation)], p=0.25),
        ])
    steps.extend([T.ToTensor(), T.Normalize(mean, std)])
    return T.Compose(steps)


def apply_checkpoint(model, architecture, state):
    if architecture == GEND:
        trainable_modules(model, GEND, 1)
        expected = {name for name, param in model.named_parameters() if param.requires_grad}
        if state.keys() != expected:
            raise ValueError("The GenD delta does not match the LayerNorm and classifier parameters.")
        model.load_state_dict(state, strict=False)
    else:
        model.load_state_dict(state, strict=True)


def restore_model(architecture, checkpoint=None):
    model = build_model(architecture, pretrained=False)
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["model"] != architecture:
            raise ValueError("Checkpoint architecture mismatch.")
        apply_checkpoint(model, architecture, payload["weights"])
    elif architecture != GEND:
        raise ValueError("A trained CNN checkpoint is required.")
    return model.eval()
