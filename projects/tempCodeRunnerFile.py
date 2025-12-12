
plt.plot(frames, fps_values, marker='o', linestyle='-', color='#1f77b4', label='FPS', linewidth=2)

# Plot Objects Tracked
plt.plot(frames, objects_tracked, marker='s', linestyle='--', color='#ff7f0e', label='Objects Tracked', linewidth=2)

# Titles and labels
plt.title("YOLOv8 Real-Time Object Tracking Performance", fontsize=16, fontweight='bold')
plt.xlabel("Frame Number", fonts