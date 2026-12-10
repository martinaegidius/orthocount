Computer CUDA version: 13.0 

But PASCAL GPUs not supported by base cuda 13.0 pytorch version anymore. 
Uninstalled pytorch and torchvision for 13.0 

Retrying with 12.6 version. 
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

-> this worked. We proceed with this version and will use lighting. MMDetector makes more sense if we benchmark a lot, but we won't benchmark a lot as we just need a count and this computer is a brick. 


moved preprocessing data.py into data/preprocessing.py. Has not been debugged in this version, but config paths have been updated. May introduce some path errors.  Test for RF2026 data 


train sample 11.png from eval: has two pavillions marked as rented but they are white. -> fixed 


We will not infer for zone_Car. It is simply troo much out of distribution for the rest of the festival site. Count these zones manually, they are quick as well. 

later:
plot mAP evolution as function of time. Need tune learning rate. 
implement per sample metrics (maybe unecessary)
active learning pipeline


#TODO 

#### Analysis
- [ ] community, regular, special - roskilde festival camping map 
- [ ] per areal 
- [ ] god ide: dato for billede - se om du kan finde  
- [ ] lejede pavillioner til rådighed 


hvor mange skal de bruge? 


#### 2026 
Fixing the transformation - the 2026 data is missing the geotransform. But I think we should be fine by just: 
1. identifying a keypoint in both orthofotos
2. Checking the offset 
3. Applying the transform manually. 


upper left corner of black box on house, thumb touching the corner
2026: coordinate, EPSG:25832 with identity geotransform: 
16653.086, -27086.950
(local raster coords, but each pixel is interpreted as one meter, whereas it in reality is just 10cm)

-> calculate the actual physical offset: 
dx, dy = 16653.086*0.1, 27086.950*0.1 = 1665.3086m, 2708.6950m 

2025, EPSG:25832 with proper geotransform, i.e. is eastern, northern :
693007.239, 6167325.717

now we can compute the actual upper left UTM coordinate:
X = 693007.239m-1665.3086m = 691341.9304m, Y = 6167325.717m-2708.6950m = 6170034.4120m

In UTM easting, northern. 
Created a vrt to check, and it fits well. 


Updating labels 2026: 
Community camping types: 
Clean Out Loud, Settle’n Share, Common Ground, Leave No Trace, Dream City, Roskilde Road Trip and Handicamp.

Special: Renting, Get a silent place, get a silent spot, Get A Place, Get A Late Spot, caravan

Regular: all others, including Bring your own tent and find an open spot
Volunteer: Volunteer



# Data drift - "Saksepavillioner" i 2026
Luckily we have already a placeholder "negative" class for rectangular pavillions which was weakly imposed in 2025 for getting better "rented", "white" and "other" pavillion performance. Weights should be weak, so we will simply retrain for 2026 using actual labels for rectangular pavillions. 

