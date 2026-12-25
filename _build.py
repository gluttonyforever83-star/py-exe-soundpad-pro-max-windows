import PyInstaller.__main__
PyInstaller.__main__.run(["--noconfirm","--onefile","--noconsole","--name","soundpad_pro_max_windows","--runtime-hook","_rt_hook.py","--add-data","run.bat;.","--add-data","README_RU.md;.","main.py"])
