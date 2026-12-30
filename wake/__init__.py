import os

# Hand the GPU short batches of model work, so the 3D view can draw between them.
# On an M1 this lifts the view from about 40 to 60 fps while mapping, at no cost to the model.
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "4")
