import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


_MODELS = {}
_TOKENIZER = {}

def all_miniLM_L6_v2_mean_pooling(model_output, attention_mask: torch.Tensor):
    # Mean Pooling - Take attention mask into account for correct averaging
    token_embeddings = model_output[0] # First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def all_miniLM_L6_v2_text_embedding(text: str):
    encoded_input = _TOKENIZER["sentence-transformers/all-MiniLM-L6-v2"]([text], padding=True, truncation=True, return_tensors='pt')

    with torch.no_grad():
        model_output = _MODELS["sentence-transformers/all-MiniLM-L6-v2"](**encoded_input)

    text_embeddings = all_miniLM_L6_v2_mean_pooling(model_output, encoded_input['attention_mask'])

    # Normalize embedding
    text_embedding = F.normalize(text_embeddings, p=2, dim=1)[0]

    return text_embedding

def embed_text(text: str, method="sentence-transformers/all-MiniLM-L6-v2") -> torch.Tensor:
    if method == "sentence-transformers/all-MiniLM-L6-v2":
        if "sentence-transformers/all-MiniLM-L6-v2" not in _MODELS:
            _MODELS["sentence-transformers/all-MiniLM-L6-v2"] = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        if "sentence-transformers/all-MiniLM-L6-v2" not in _TOKENIZER:
            _TOKENIZER["sentence-transformers/all-MiniLM-L6-v2"] = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        return all_miniLM_L6_v2_text_embedding(text)