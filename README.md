# SGLATrack (CVPR 2025)

*Similarity-Guided Layer-Adaptive Vision Transformer for UAV Tracking*

V1 uses a single vision transformer to match the target template against the search region in each frame. After the early encoder layers, a lightweight selector chooses one of the remaining layers to run before the tracker predicts the bounding box. A layer-wise similarity loss trains the selector to make this choice for each input, reducing computation during tracking.

[Paper](https://arxiv.org/abs/2503.06625) · [V1 code and instructions](SGLATrackV1/README.md)

![V1 architecture showing the template and search tokens passing through a shared encoder, a layer selector, and the box prediction head.](assets/1overall.png)

# SGLATrackV2 (TPAMI 2026)

*Learning Adaptive Two-Stream One-Stage Vision Transformers for Real-Time UAV Tracking*

V2 encodes the target template once in the first frame and caches its features. In each later frame, the search branch uses those features from its first layer and applies V1’s layer selection to skip redundant computation. To follow changes in the target’s appearance, it also carries a few search tokens that best match the template into the next frame.

[Paper](https://ieeexplore.ieee.org/abstract/document/11812706/) · [V2 code and instructions](SGLATrackV2/README.md)

![V2 architecture showing the cached template branch and the adaptive search branch, with selected search tokens passed to the next frame.](assets/2overall.png)

Run the commands in each version’s README from its directory (`SGLATrackV1` or `SGLATrackV2`).
