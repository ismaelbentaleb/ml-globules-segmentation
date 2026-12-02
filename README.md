**SELECTED FEATURE: B - GLOBULES**

We need to teach a neural network to locate where the globules are inside a skin image.

In the images provided to us, it already states whether there are globules or not (they are labeled at the image level), but it does not tell us in which pixels they are located.

**WHAT WE HAVE TO DO:** Manually mark where the globules are in the images (label/annotate them in CVAT).

Once we have all the images marked, we will have to train a segmentation model (**TO BE CHOSEN**) that returns the image with a mask over the globules. In other words, it must detect whether or not there are globules and also indicate where they are (which is why we need to feed it the manually segmented data).

After this, we will have to evaluate how well the model works. To do so, we will need to compute the evaluation metrics, and we will also have to compare it with other models. That is why I propose **EACH OF US TRAINS ONE MODEL**. I have three proposals, but I prefer that each person chooses one so we can compare them.

1. **WE MUST SPLIT THE DATA:**
   We are given ~3,500 images. From among them, we have to take only those that have `globules_regular` or `globules_irregular` set to `1`.
   From all the ones that have one of those two features set to `1`, we have to select them and, **TAKING INTO ACCOUNT THE `SPLIT_GROUP_ID`**, divide them into train and test:
   * **20 pilot:** to unify criteria and fix inconsistencies.
   * **120 train and validation**
   * **30 test** (these must also be annotated to obtain the ground truth, but must never be used for training or model tuning).

2. **CONVERT CVAT ANNOTATIONS TO MASKS FOR TRAINING**

3. **ONCE LABELED, WE MUST PREPROCESS AND TRANSFORM THE DATA:**
   * **PREPROCESS:** Adjust the size of the images and their masks.
   * **TRANSFORM:** From the data we have, we need to generate more images to properly feed the neural network—we need augmented, cropped, resized, rotated, contrast-adjusted, color-adjusted images, etc. **THERE ARE PYTHON LIBRARIES THAT DO THIS QUITE WELL.**

4. **HERE, EACH OF US WILL TRAIN A MODEL THAT WE WILL DECIDE TODAY; WE WILL COMPARE THEM AGAINST EACH OTHER AND AGAINST AN EASY-TO-IMPLEMENT ALTERNATIVE SUCH AS DeepLabV3+ OR SegFormer**

5. **Write an IEEE-format report and submit the code, annotations/masks, and documentation.**


pasos segun el profesor negro

- entender ls features
- localizarlas en el cvat 
- splits (lo tenemos) ppensar si renta mas balanzed or invalanced. 
segmentacion (propone un encoder con Unet) extrae las features for us 
-usar segformer (investigar) es un transformer for segmentation de nvidia  o SAM de facebook o med sam que es pa medical purposes 

para segmentar la lesion de la piel usamos dermosegdift pa sacar la lesion de la piel 
-el image size es importante bro aplicar lo que ya hemos dicho 
center cropping or predding an d padding 

- medsam dermosegdift and segformer must be applyed after the CVAT 