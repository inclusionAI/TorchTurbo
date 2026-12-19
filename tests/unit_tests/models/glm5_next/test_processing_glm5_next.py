from unittest.mock import patch

import pytest
from transformers.models.glm4v.processing_glm4v import Glm4vProcessor

from torchturbo.models.glm5_next.processing_glm5_next import Glm5NextProcessor


@pytest.mark.parametrize("config", [None, "{}"])
def test_load_separate_processor_configs(tmp_path, config):
    if config is not None:
        (tmp_path / "processor_config.json").write_text(config, encoding="utf-8")

    with patch.object(Glm4vProcessor, "from_pretrained") as load:
        processor = Glm5NextProcessor.from_pretrained(tmp_path, local_files_only=True)

    load.assert_called_once_with(tmp_path, local_files_only=True)
    assert processor is load.return_value
