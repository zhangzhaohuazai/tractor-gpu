from setuptools import setup, find_packages

setup(
    name='tractor_gpu',
    version='1.0.0',
    description='GPU-accelerated version of the Tractor astronomical image analysis package',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    author='zhangzhaohuazai',
    author_email='xxx.email@example.com',
    url='https://github.com/zhangzhaohuazai/tractor_gpu',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'scipy',
        'cupy>=10.0.0',
        'astrometry>=4.3.0'
    ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
    python_requires='>=3.7',
)