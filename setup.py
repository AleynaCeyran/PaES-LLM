from setuptools import setup, find_packages

setup(
    name="paes-llm",
    version="0.1.0",
    description="Paraconsistent Energy-Saving LLM: Belnap L4 epistemic gating for efficient inference",
    author="Aleyna Ceyran, Jair Minoro Abe",
    packages=find_packages(exclude=["tests", "experiments", "notebooks"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "datasets>=2.0.0",
        "accelerate>=0.20.0",
        "pyyaml>=6.0",
    ],
)
