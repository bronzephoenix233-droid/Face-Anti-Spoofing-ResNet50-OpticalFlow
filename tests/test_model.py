import importlib.util
import unittest


class ModelConstructionTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "torch not installed")
    def test_model_initializes_without_pretrained_weights(self) -> None:
        from face_antispoofing.model import create_fusion_resnet50

        model = create_fusion_resnet50(pretrained=False)
        self.assertTrue(hasattr(model, "classifier"))


if __name__ == "__main__":
    unittest.main()
