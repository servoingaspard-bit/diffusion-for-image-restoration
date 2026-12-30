import matplotlib.pyplot as plt
from diffusion_for_image_restoration.data.spiral import sample_spiral

x = sample_spiral(5000)
plt.scatter(x[:, 0], x[:, 1], s=1); plt.axis("equal"); plt.show()