import numpy as np
import torch

from scene_router.nets import N_CLASSES, Student, Teacher, distillation_loss
import _data
import train_student


def test_student_tiny_shapes():
    out = Student(tiny=True)(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, N_CLASSES)


def test_student_real_architecture_without_weights():
    net = Student(pretrained=False).eval()
    assert sum(p.numel() for p in net.parameters()) < 6_000_000
    with torch.no_grad():
        assert net(torch.zeros(1, 3, 224, 224)).shape == (1, 3)


class Fake(torch.nn.Module):
    """Stands in for the DINOv2 backbone: a last_hidden_state of 1 + 4 tokens."""
    def forward(self, pixel_values):
        n = pixel_values.shape[0]
        h = torch.arange(5 * 8, dtype=torch.float32).view(1, 5, 8).repeat(n, 1, 1)
        return type("O", (), {"last_hidden_state": h})()


def test_teacher_reads_class_token_and_mean_patch_through_the_head():
    t = Teacher(Fake(), dim=8)
    feats = t.features(torch.zeros(2, 3, 4, 4))
    assert feats.shape == (2, 16)
    assert torch.equal(feats[0, :8], torch.arange(8, dtype=torch.float32))
    assert torch.allclose(feats[0, 8:], torch.arange(8, 40, dtype=torch.float32).view(4, 8).mean(0))
    t.mean.fill_(1.0)
    t.scale.fill_(2.0)
    assert torch.allclose(t.read(feats), t.head((feats - 1.0) / 2.0))


def test_distillation_weight_zero_is_plain_cross_entropy():
    z, y = torch.randn(6, 3), torch.tensor([0, 1, 2, 0, 1, 2])
    assert torch.allclose(distillation_loss(z, torch.randn(6, 3), y, weight=0.0), torch.nn.functional.cross_entropy(z, y))


def test_distillation_loss_follows_the_teacher():
    y = torch.tensor([0, 0, 0, 0])
    teacher = torch.tensor([[0.0, 5.0, 0.0]] * 4)             # the teacher thinks class 1
    towards = torch.tensor([[0.0, 5.0, 0.0]] * 4)
    away = torch.tensor([[5.0, 0.0, 0.0]] * 4)
    assert distillation_loss(towards, teacher, y) < distillation_loss(away, teacher, y) + 100
    # same hard label: the part that depends on the teacher is smaller when the student agrees with it
    kl_only = lambda s: distillation_loss(s, teacher, y, weight=1.0)
    assert kl_only(towards) < 1e-6 < kl_only(away)


def test_distillation_loss_scales_with_temperature_squared():
    s, t, y = torch.randn(8, 3), torch.randn(8, 3), torch.zeros(8, dtype=torch.long)
    for temp in (1.0, 2.0, 4.0):
        kl = torch.nn.functional.kl_div(torch.log_softmax(s / temp, 1), torch.softmax(t / temp, 1), reduction="batchmean")
        assert torch.allclose(distillation_loss(s, t, y, weight=1.0, temperature=temp), temp * temp * kl, atol=1e-5)


def test_learning_rate_schedule():
    assert train_student.lr_at(0) < train_student.lr_at(199) <= train_student.LR
    assert abs(train_student.lr_at(train_student.WARMUP) - train_student.LR) < 1e-9
    assert train_student.lr_at(train_student.STEPS - 1) < 1e-5


def test_gpu_augment_shape_and_range():
    x = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (4, 256, 256, 3), dtype=np.uint8))
    out = _data.gpu_augment(x, torch.Generator().manual_seed(0))
    assert out.shape == (4, 3, 224, 224) and torch.isfinite(out).all()
    assert out.min() >= -2.2 and out.max() <= 2.7


def test_gpu_augment_mirrors_some_pictures():
    ramp = torch.arange(256, dtype=torch.uint8).view(1, 1, 256, 1).repeat(64, 256, 1, 3).reshape(64, 256, 256, 3)
    out = _data.gpu_augment(ramp, torch.Generator().manual_seed(1))
    slope = (out[:, 0, 100, 200] - out[:, 0, 100, 20])
    assert (slope > 0).any() and (slope < 0).any()


def test_batches_are_seeded_and_resume():
    images = np.arange(20 * 2 * 2 * 3, dtype=np.uint8).reshape(20, 2, 2, 3)
    labels = np.arange(20)
    a = _data.batches(images, labels, 5, seed=3)
    first = [next(a)[1].tolist() for _ in range(6)]
    b = _data.batches(images, labels, 5, seed=3, start=2)
    assert next(b)[1].tolist() == first[2]
    assert sorted(sum(first[:4], [])) == list(range(20))       # one pass shows every photo once


def test_distillation_loss_mixes_the_two_parts_by_the_weight():
    s, t, y = torch.randn(8, 3), torch.randn(8, 3), torch.randint(0, 3, (8,))
    ce, kd = distillation_loss(s, t, y, weight=0.0), distillation_loss(s, t, y, weight=1.0)
    assert torch.allclose(distillation_loss(s, t, y, weight=0.5), 0.5 * ce + 0.5 * kd, atol=1e-5)
    assert torch.allclose(distillation_loss(s, t, y, weight=0.25), 0.75 * ce + 0.25 * kd, atol=1e-5)
