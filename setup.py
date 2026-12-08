import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="ptsnet",
    version="0.1.7",
    author="Gerardo Riano",
    author_email="griano@utexas.edu",
    description="Parallel Transient Simulation in Water Networks",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/gandresr/PTSNET",
    license="Unlicense",
    python_requires=">=3.10",
    project_urls={
        "Bug Tracker": "https://github.com/gandresr/PTSNET/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
    packages=setuptools.find_packages(),
    include_package_data=True,
    install_requires=[
        "numpy>=2.2.6",
        "scipy>=1.13",
        "pandas>=2.0",
        "networkx>=3.0",
        "numba>=0.61.2",
        "tqdm>=4.66",
        "mpi4py>=3.1",
        "h5py>=3.12",
        "wntr>=1.5,<2",
    ],
    extras_require={
        "analytics": ["kneed>=0.8"],
        "plot": ["matplotlib>=3.8"],
        "test": ["pytest>=8"],
    },
)
