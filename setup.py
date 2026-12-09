from setuptools import find_packages, setup

setup(
    name="think-infer",
    version="0.1.0",
    packages=find_packages(include=["think_infer*"]),
    entry_points={"console_scripts": ["think-infer=think_infer.cli:main"]},
)
