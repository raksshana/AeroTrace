"""Vision layer: camera geometry (pure NumPy) and feature tracking (OpenCV, optional).

``camera`` has no dependency beyond NumPy. ``tracking`` needs the optional
``vision`` extra (``pip install -e ".[vision]"``, OpenCV) and is imported
only where images are processed.
"""
