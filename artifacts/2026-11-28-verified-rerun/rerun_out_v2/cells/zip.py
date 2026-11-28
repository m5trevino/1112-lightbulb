import shutil,os
shutil.make_archive("/content/rerun_out_v2","zip",OUT_DIR)
print(os.path.getsize("/content/rerun_out_v2.zip"), sorted(os.listdir(OUT_DIR)))
