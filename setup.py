from setuptools import setup, find_packages

setup(
    name="inferkit",
    version="0.1.0",
    description="Self-hosted ML inference API gateway with AMD ROCm multi-GPU support",
    author="Akbar S",
    url="https://github.com/akbarzdev/inferkit",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "fastapi>=0.100.0",
        "uvicorn[standard]>=0.23.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
        "prometheus-client>=0.17.0",
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "redis": ["redis>=5.0.0"],
        "dev": ["pytest", "httpx", "black", "ruff"],
    },
    entry_points={
        "console_scripts": [
            "inferkit=src.main:main",
        ],
    },
)
