"""Forward FLOPs for packed GLM-5.3-Flash text, images and videos."""

from torchturbo.engine.metrics.flops import ComputeProfile
from torchturbo.models.glm5_next.configuration_glm5_next import Glm5NextConfig
from torchturbo.models.glm5_next.mfu import Glm5NextFlops


def _components(config, images=None, videos=None):
    profile = ComputeProfile(
        batch_size=1,
        seq_length=32,
        seq_segments=[12, 20],
        image_grid_thw=images,
        video_grid_thw=videos,
    )
    return Glm5NextFlops(config, profile).components()


def test_text_only_matches_decoder_without_vision_config():
    config = Glm5NextConfig()
    components = _components(config)

    assert components == _components(config.text_config)
    assert not any(c.name.startswith("vision") for c in components)


def test_image_adds_only_vision_encoder_and_projector():
    config = Glm5NextConfig(
        vision_config=dict(
            depth=2,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            patch_size=3,
            temporal_patch_size=2,
            in_channels=3,
            spatial_merge_size=2,
            out_hidden_size=24,
            projection_intermediate_size=48,
        )
    )
    components = _components(config, images=[(1, 4, 6)])
    assert components[:-1] == _components(config)
    assert components[-1].name.startswith("vision")

    # Count multiply-adds for 24 patches and 6 merged tokens.
    patch_embed = 24 * (3 * 2 * 3**2) * 16
    attention = 4 * 24 * 16**2 + 2 * 24**2 * 16
    mlp = 3 * 24 * 16 * 32
    downsample = 6 * (2**2 * 16) * 24
    merger = 6 * (24**2 + 3 * 24 * 48)
    expected = 2 * (patch_embed + 2 * (attention + mlp) + downsample + merger)
    assert components[-1].fwd_flops == expected


def test_video_frames_attend_independently():
    config = Glm5NextConfig()
    video = _components(config, videos=[(2, 4, 4)])
    frames = _components(config, videos=[(1, 4, 4), (1, 4, 4)])
    image = _components(config, images=[(1, 4, 4)])

    assert video[-1].fwd_flops == frames[-1].fwd_flops == 2 * image[-1].fwd_flops


def test_mixed_grids_add_independent_vision_costs():
    config = Glm5NextConfig()
    images = [(1, 4, 4), (1, 2, 6)]
    videos = [(2, 4, 6)]
    mixed = _components(config, images, videos)
    expected = sum(_components(config, images=[grid])[-1].fwd_flops for grid in images)
    expected += _components(config, videos=videos)[-1].fwd_flops

    assert mixed[:-1] == _components(config)
    assert mixed[-1].fwd_flops == expected
