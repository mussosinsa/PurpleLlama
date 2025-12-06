# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""
Configuration module for LlamaFirewall.

This module provides a simple command-line interface for configuring LlamaFirewall
with the necessary tokens and API keys.
"""

import os

import typer
from huggingface_hub import HfFolder, login

# Default model name for PromptGuard
DEFAULT_MODEL_NAME = "meta-llama/Llama-Prompt-Guard-2-86M"


def set_key_in_environment(key_name: str, key_value: str) -> bool:
    """
    Set an environment variable in the current process and provide a command to export it.

    Args:
        key_name: The name of the environment variable.
        key_value: The value of the environment variable.

    Returns:
        bool: True if the key was set successfully, False otherwise.
    """
    try:
        # Set the key in the current process environment
        os.environ[key_name] = key_value

        # Print the export command that can be copied and pasted
        print(
            "\n⚠️  중요: 키가 이 Python 프로세스에 설정되었지만 셸에는 설정되지 않았습니다."
        )
        print("   셸에서 사용하려면 다음 명령어를 복사하여 붙여넣으세요:")
        print(f'\n   export {key_name}="{key_value}"')
        print(f"\n   이 명령을 실행한 후 다음으로 확인하세요: echo ${{{key_name}}}")

        return True
    except Exception as e:
        print(f"{key_name} 설정 중 오류 발생: {e}")
        return False


def check_model_availability(model_name: str = DEFAULT_MODEL_NAME) -> bool:
    """
    Check if the model is available locally.

    Args:
        model_name: The name of the model to check.

    Returns:
        bool: True if the model is available locally, False otherwise.
    """
    # Set the local path for the model if not already set
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")

    model_path = os.path.expanduser(
        os.path.join(os.environ["HF_HOME"], model_name.replace("/", "--"))
    )

    return os.path.exists(model_path)


def download_model(model_name: str = DEFAULT_MODEL_NAME) -> bool:
    """
    Download a model from Hugging Face.

    Args:
        model_name: The name of the model to download.

    Returns:
        bool: True if the model was downloaded successfully, False otherwise.
    """
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # Set the local path for the model
        if not os.environ.get("HF_HOME"):
            os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")

        model_path = os.path.expanduser(
            os.path.join(os.environ["HF_HOME"], model_name.replace("/", "--"))
        )

        # Check if the user is logged in to Hugging Face
        if not HfFolder.get_token():
            print("모델을 다운로드하려면 Hugging Face에 로그인해야 합니다.")
            login()

        # Download and save the model and tokenizer
        print(f"모델 다운로드 중: {model_name}...")
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Save the model and tokenizer locally
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)

        print(f"모델이 다운로드되어 저장되었습니다: {model_path}")
        return True
    except Exception as e:
        print(f"모델 다운로드 중 오류 발생: {e}")
        return False


def check_together_key() -> bool:
    """
    Check if the Together API key is set in the environment.

    Returns:
        bool: True if the key is set, False otherwise.
    """
    # Check both TOGETHER_API_KEY and TOGETHER_API_TOKEN (some users might use either)
    key = os.environ.get("TOGETHER_API_KEY")
    token = os.environ.get("TOGETHER_API_TOKEN")

    # If either is set, consider it valid
    return bool(key or token)


def check_tokenizers_parallelism() -> bool:
    """
    Check if the TOKENIZERS_PARALLELISM environment variable is set to true.

    Returns:
        bool: True if the variable is set to true, False otherwise.
    """
    parallelism = os.environ.get("TOKENIZERS_PARALLELISM", "").lower()
    return parallelism == "true"


def run_configure() -> None:
    """
    Configure LlamaFirewall with the necessary tokens and API keys.

    This function checks for the availability of models and API keys,
    and helps the user set them up if they are not available.
    """
    print("=== LlamaFirewall 설정 ===\n")

    # Check for model availability
    print("모델 가용성 확인 중...")
    model_available = check_model_availability()

    if model_available:
        print(f"✅ 모델 {DEFAULT_MODEL_NAME}을(를) 로컬에서 사용할 수 있습니다.")
    else:
        print(f"❌ 모델 {DEFAULT_MODEL_NAME}을(를) 로컬에서 사용할 수 없습니다.")
        print("참고: Prompt Guard 스캐너가 작동하려면 이 모델이 필요합니다.")
        download = typer.confirm(
            "지금 다운로드하시겠습니까? (Prompt Guard를 사용하지 않으려면 건너뛸 수 있습니다)",
            default=True,
        )

        if download:
            success = download_model()
            if success:
                print("✅ 모델이 성공적으로 다운로드되었습니다.")
            else:
                print("❌ 모델 다운로드에 실패했습니다.")
                print("나중에 'llamafirewall configure'를 실행하여 다시 시도할 수 있습니다.")
        else:
            print(
                "모델 다운로드를 건너뜁니다. 나중에 'llamafirewall configure'를 실행하여 다운로드할 수 있습니다."
            )

    # Check for TOKENIZERS_PARALLELISM environment variable
    print("\nTOKENIZERS_PARALLELISM 환경 변수 확인 중...")
    tokenizers_parallelism_set = check_tokenizers_parallelism()

    if tokenizers_parallelism_set:
        print("✅ TOKENIZERS_PARALLELISM이 환경에서 true로 설정되어 있습니다.")
    else:
        print("❌ TOKENIZERS_PARALLELISM이 환경에서 true로 설정되어 있지 않습니다.")
        print(
            "참고: Prompt Guard를 병렬로 사용할 계획이라면 이 변수를 설정하는 것이 좋습니다."
        )
        print("      필수는 아니지만 토큰화 성능을 향상시킬 수 있습니다.")
        print("\n변수를 설정하려면 터미널에서 다음 명령을 실행하세요:")
        print('export TOKENIZERS_PARALLELISM="true"')

    # Check for Together API key
    print("\nTogether API 키 확인 중...")
    together_key_set = check_together_key()

    if together_key_set:
        print("✅ Together API 키가 환경에서 감지되었습니다.")
    else:
        print("❌ Together API 키가 환경에 설정되어 있지 않습니다.")
        print("참고: Alignment Check 스캐너가 작동하려면 이 키가 필요합니다.")
        print("\n키를 설정하려면 터미널에서 다음 명령을 실행하세요:")
        print('export TOGETHER_API_KEY="your_together_api_key_here"')
        print("\nTogether API 키는 https://together.ai 에서 받을 수 있습니다")

    print("\n=== 설정 요약 ===")
    print(f"모델: {'사용 가능' if check_model_availability() else '사용 불가'}")
    print(f"Together API 키: {'설정됨' if check_together_key() else '설정 안 됨'}")
    print(
        f"TOKENIZERS_PARALLELISM: {'설정됨' if check_tokenizers_parallelism() else '설정 안 됨'}"
    )

    print("\n설정이 완료되었습니다!")
    print(
        "언제든지 'llamafirewall configure'를 다시 실행하여 설정을 업데이트할 수 있습니다."
    )


# For backward compatibility
configure = run_configure

if __name__ == "__main__":
    run_configure()
