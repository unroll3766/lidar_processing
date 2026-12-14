LiDAR processing pipeline (from E57)  
Each scan position needs its own UID

## Per individual scan position:

* Voxel downsample to user choice (default, 0.01 m)  
* Occlusion check w/ OctoMap or similar at user choice voxels (default, 0.10 m)  
* Save voxel grid with occupied, empty, and unknown voxels

## Requirements

[https\://github.com/wkentaro/octomap-python](https://github.com/wkentaro/octomap-python) for OctoMap  
[https\://github.com/PDAL/PDAL](https://github.com/PDAL/PDAL) for ICP and point cloud classification

## Scan-scan registration

Anchor \= the cloud that does not move   
Target \= the cloud that moves  
We start with the center scan as the anchor (the scan closest to the average of all scan positions)

* Compare the voxel grids used in the occlusion check between the anchor and remaining scan positions. For the purposes of this check, align all scans to a shared grid so that voxels overlap (default, 0.10 m)  
* Select the target scan with the following criteria. When comparing voxel grids, ensure that they are aligned between anchor and target scans.  
  * Select the scan with the highest agreement between occupied voxels (count of voxels that are occupied in both anchor and scan).  
  * If the above criteria are tied, select the highest agreement between empty voxels (count of voxels that are empty in both anchor and scan).  
  * If the above criteria are tied, select the scan with the lowest proportion of unknown voxels (count of unknown voxels divided by the count of all voxels)  
  * If the above criteria are tied, randomly select from tied scans.  
  * Recalculate the occlusion grid of the newly merged points.  
* Register the target point cloud to the anchor using ICP (translation only, no rotation). Save transformation matrix as target\_UID\_coarse\_registration  
* Apply a secondary registration to the target using ICP (translation and rotation). Save transformation matrix as target\_UID\_fine\_registration. Note: The fine registration should incorporate the translation from the coarse registration as well.  
* Merge the anchor and registered point clouds, voxel downsample to the user chosen point cloud resolution (default, 0.01 m). This merged point cloud becomes the new anchor.  
* Repeat until all scan positions have been registered.  
* For the original scans, apply the corresponding fine registration matrix. Merge the scans into one point cloud, voxel downsample to the user chosen point cloud resolution (default, 0.01 m), and save the point cloud as a .laz with all relevant E57 data as extra dims.

## Multiple plot registration

Anchor \= the cloud that does not move   
Target \= the cloud that moves  
We start with the oldest scan as the anchor

* If multiple plots are available, crop them all to a user specified shape (rectangle/circle) and size (default, 30 m length/width for rectangle, 15 m radius for circle) around plot center  
* The oldest unregistered plot is selected as the target.  
* Register the target to the anchor using ICP (translation and rotation). Save the transformation matrix as plot\_UID\_target\_year\_anchor\_year\_registration  
* The registered target becomes the new anchor. Repeat until all plots have been registered  
* For each plot, apply the corresponding registration to the full point cloud.

## ALS registration

* If plots are coincident with ALS, find the TLS with the closest temporal match. If there’s a tie, pick the later TLS.  
* ALS is the target, while TLS is the anchor.  
* Register target to the anchor using ICP (no rotation). Invert the matrix and save as TLS\_UID\_ALS\_UID\_coarse\_registration.  
* Register target to the anchor using ICP (w/ rotation). Invert the matrix and save as TLS\_UID\_ALS\_UID\_fine\_registration. Note: The fine registration should incorporate the translation from the coarse registration as well.  
* Apply the fine registration matrix to all the registered TLS plots.

## Plot processing

* Statistical outlier filter  
* SMRF ground filter  
* HAG classification  
* Veg assignment  
* Save as .laz, preserve all prior extra dims and add the HAG.