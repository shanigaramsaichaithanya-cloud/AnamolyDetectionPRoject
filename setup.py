from setuptools import setup, find_packages

setup(
    name="financial-anomaly-detection",
    version="2.0.0",
    description="Real-time financial transaction anomaly detection pipeline",
    author="Your Name",
    author_email="your.email@company.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "xgboost>=2.0",
        "scikit-learn>=1.4",
        "pyspark>=3.5",
        "mlflow>=2.10",
        "boto3>=1.34",
        "pyyaml>=6.0",
        "loguru>=0.7",
        "click>=8.1",
    ],
    entry_points={
        "console_scripts": [
            "train-model=src.models.trainer:main",
            "deploy-model=src.api.inference:cli",
        ]
    },
)
