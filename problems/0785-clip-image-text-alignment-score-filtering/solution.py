import numpy as np

def clip_score_filter(image_embeds, text_embeds, threshold: float):
    """
    Compute pairwise cosine similarities between image and text embeddings
    (assumed L2-normalized) and zero out entries below `threshold`.

    Returns:
        Nested list of shape (n_images, n_texts).
    """
    if not (image_embeds and text_embeds):
        return []
    image_embeds = np.array(image_embeds)
    text_embeds = np.array(text_embeds)

    cos_sims = image_embeds @ np.transpose(text_embeds)
    
    threshold_array = np.full_like(cos_sims,0.5)
    threshold_check = np.less(threshold_array,cos_sims,dtype=object)

    return np.multiply(cos_sims, threshold_check)
    pass
