import ttnn

d = ttnn.open_device(device_id=0)

print(d.compute_with_storage_grid_size())

ttnn.close_device(d)
