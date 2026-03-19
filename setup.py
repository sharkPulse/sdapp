from setuptools import setup

setup(
    name='SharkTrackApp',
    version='1.0',
    description='Shark Tracking and Video Processing App',
    packages=['scripts', 'ui'],
    install_requires=[
        'torch',
        'opencv-python',
        'pandas',
        'PyQt5',
        'ultralytics'
    ],
    entry_points={
        'console_scripts': ['sharktrack=ui.main:main'],
    }
)

