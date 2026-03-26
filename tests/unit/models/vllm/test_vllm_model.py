# MIT License

# Copyright (c) 2025 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from transformers import AutoTokenizer

from lighteval.models.model_input import GenerationParameters
from lighteval.models.vllm.vllm_model import VLLMModel, VLLMModelConfig
from lighteval.tasks.requests import Doc


class TestVLLMTokenizerCreation(unittest.TestCase):
    def test_tokenizer_created_with_correct_revision(self):
        config = VLLMModelConfig(
            model_name="lighteval/different-chat-templates-per-revision", revision="new_chat_template"
        )
        vllm_tokenizer = VLLMModel.__new__(VLLMModel)._create_auto_tokenizer(config)
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            revision=config.revision,
        )
        self.assertEqual(vllm_tokenizer.chat_template, tokenizer.chat_template)


class TestVLLMModelUseChatTemplate(unittest.TestCase):
    @patch("lighteval.models.vllm.vllm_model.VLLMModel._create_auto_model")
    def test_vllm_model_use_chat_template_with_different_model_names(self, mock_create_model):
        """Test that VLLMModel correctly calls uses_chat_template with different model names."""
        test_cases = [
            ("Qwen/Qwen3-0.6B", True),
            ("gpt2", False),
        ]

        for model_name, expected_result in test_cases:
            with self.subTest(model_name=model_name):
                # We skip the model creation phase
                mock_create_model.return_value = Mock()

                config = VLLMModelConfig(model_name=model_name)
                model = VLLMModel(config)

                self.assertEqual(model.use_chat_template, expected_result)
                self.assertEqual(model.use_chat_template, model._tokenizer.chat_template is not None)


class TestVLLMGenerativeBatching(unittest.TestCase):
    def test_greedy_until_uses_per_request_sampling_params(self):
        model = VLLMModel.__new__(VLLMModel)
        model.config = VLLMModelConfig(
            model_name="gpt2",
            max_model_length=6,
            generation_parameters=GenerationParameters(temperature=0.7),
        )
        model.use_chat_template = False
        model.data_parallel_size = 1
        model.tensor_parallel_size = 1
        model._max_length = 6
        model._add_special_tokens = False
        model.prompt_manager = Mock()
        model.prompt_manager.prepare_prompt.side_effect = lambda doc: doc.query

        class DummyTokenizer:
            def __call__(self, contexts, add_special_tokens):
                return {
                    "input_ids": [
                        list(range(8)),
                        list(range(100, 108)),
                        list(range(200, 208)),
                    ]
                }

        model._tokenizer = DummyTokenizer()

        captured = {}

        def fake_generate(inputs, sampling_params):
            captured["inputs"] = inputs
            captured["sampling_params"] = sampling_params
            outputs = []
            for index, (input_ids, params) in enumerate(zip(inputs, sampling_params)):
                completions = [
                    SimpleNamespace(text=f"sample-{index}-{sample_idx}", token_ids=[index, sample_idx])
                    for sample_idx in range(params.n)
                ]
                outputs.append(SimpleNamespace(prompt_token_ids=input_ids, outputs=completions))
            return outputs

        model._generate = Mock(side_effect=fake_generate)

        docs = [
            Doc(
                query="first",
                choices=[""],
                gold_index=0,
                generation_size=1,
                stop_sequences=["FIRST_STOP"],
                use_logits=True,
                num_samples=1,
            ),
            Doc(
                query="second",
                choices=[""],
                gold_index=0,
                generation_size=4,
                stop_sequences=["SECOND_STOP"],
                use_logits=False,
                num_samples=2,
            ),
            Doc(
                query="third",
                choices=[""],
                gold_index=0,
                generation_size=None,
                stop_sequences=["THIRD_STOP"],
                use_logits=True,
                num_samples=1,
            ),
        ]

        responses = model._greedy_until(docs)

        self.assertEqual(model._generate.call_count, 1)
        self.assertEqual(captured["inputs"], [list(range(3, 8)), list(range(106, 108)), list(range(202, 208))])

        per_request_params = captured["sampling_params"]
        self.assertEqual([params.max_tokens for params in per_request_params], [1, 4, None])
        self.assertEqual([params.stop for params in per_request_params], [["FIRST_STOP"], ["SECOND_STOP"], ["THIRD_STOP"]])
        self.assertEqual([params.n for params in per_request_params], [1, 2, 1])
        self.assertEqual([params.logprobs for params in per_request_params], [1, 0, 1])

        self.assertEqual([response.text for response in responses], [["sample-0-0"], ["sample-1-0", "sample-1-1"], ["sample-2-0"]])
        self.assertEqual([response.truncated_tokens_count for response in responses], [3, 6, 2])
