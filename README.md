**Official implementations of SGLATrack and SGLATrackV2 for real-time UAV tracking.**

# SGLATrack (CVPR 2025)

*Similarity-Guided Layer-Adaptive Vision Transformer for UAV Tracking*

Vision transformers (ViTs) have emerged as a popular backbone for visual tracking. However, complete ViT architectures are too cumbersome to deploy for unmanned aerial vehicle (UAV) tracking which extremely emphasizes efficiency. In this study, we discover that many layers within lightweight ViT-based trackers tend to learn relatively redundant and repetitive target representations. Based on this observation, we propose a similarity-guided layer adaptation approach to optimize redundant ViT layers dynamically. Our approach disables a large number of representation-similar layers, and selectively retains only a single optimal layer among them for alleviating precision drop. By incorporating this approach into existing ViTs, we tailor previously complete ViT architectures into an efficient similarity-guided layer-adaptive framework, namely SGLATrack, for real-time UAV tracking. 

[Paper](https://arxiv.org/abs/2503.06625) · [V1 code and instructions](SGLATrackV1)

![V1 architecture showing the template and search tokens passing through a shared encoder, a layer selector, and the box prediction head.](assets/1overall.png)

# SGLATrackV2 (TPAMI 2026)

*Learning Adaptive Two-Stream One-Stage Vision Transformers for Real-Time UAV Tracking*

Despite achieving certain efficiency gains, SGLATrack is still constrained by the one-stage architecture that can result in repeated template feature computations. To this end, we further propose a more efficient version, i.e., SGLATrackV2, by restructuring SGLATrack into an adaptive two-stream one-stage framework. Specifically, this novel framework consists of two separate branches: one dedicated to template feature extraction, and the other jointly handling search feature extraction and interaction. The first branch is only activated in the initial frame to cache template features, while the second branch seamlessly incorporates the SGLA approach for adaptive relation modeling in subsequent frames, thereby avoiding both frequent template feature extraction and redundant feature interaction. 

[Paper](https://ieeexplore.ieee.org/abstract/document/11812706/) · [V2 code and instructions](SGLATrackV2)

![V2 architecture showing the cached template branch and the adaptive search branch, with selected search tokens passed to the next frame.](assets/2overall.png)

Run the commands in each version’s README from its directory (`SGLATrackV1` or `SGLATrackV2`).
