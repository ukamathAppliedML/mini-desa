from setuptools import setup, find_packages

setup(
    name="mini-desa",
    version="0.1.0",
    description="Minimal implementation of DESA (Decoupled Search and Answering)",
    author="Mini-DESA Contributors",
    url="https://github.com/yourusername/mini-desa",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "accelerate>=0.25.0",
        "rank_bm25>=0.2.2",
        "tqdm>=4.65.0",
    ],
    entry_points={
        "console_scripts": [
            "desa-train=train:main",
            "desa-infer=inference:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
