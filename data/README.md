# Data layout

This directory contains the distributed COCO-LT and VOC-LT split files, label
names, captions, and class-frequency statistics.

Expected layout:

```text
data/
  coco/
    data/
      train2017/
      val2017/
    coco_lt_train.txt
    coco_lt_test.txt
    coco_labels.txt
    class_freq.pkl
  voc/
    VOCdevkit/
      VOC2007/
        JPEGImages/
      VOC2012/
        JPEGImages/
    voc_lt_train.txt
    voc_lt_test.txt
    voc_labels.txt
    class_freq.pkl
  huggingface/
    openai/
      pretrained/
        RN50.pt
        ViT-B-16.pt
  checkpoints/
    TQR_checkpoint/
```
