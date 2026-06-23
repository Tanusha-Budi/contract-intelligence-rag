from sentence_transformers import SentenceTransformer
from app.core.config import settings

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def embed_texts(texts):
    model = get_model()
    return model.encode(texts, convert_to_numpy=True).tolist()


def embed_query(query):
    return embed_texts([query])[0]
