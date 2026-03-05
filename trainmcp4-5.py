import warnings
warnings.filterwarnings('ignore')

from ultralytics import YOLO

# BILIBILI UP 魔傀面具
# 训练参数官方详解链接：https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings:~:text=a%20training%20run.-,Train%20Settings,-The%20training%20settings

# 指定显卡和多卡训练问题 统一都在<YOLOV11配置文件.md>下方常见错误和解决方案。
# 训练过程中loss出现nan，可以尝试关闭AMP，就是把下方amp=False的注释去掉。
# 训练时候输出的AMP Check使用的YOLO11n的权重不是代表载入了预训练权重的意思，只是用于测试AMP，正常的不需要理会。

if __name__ == '__main__':
    # model = YOLO('runs/MCP4-5/train/yolo11-hyper-EUCB-SC/weights/last.pt')
    model = YOLO('ultralytics/cfg/models/v6/yolov6.yaml')
    # model.load('yolo11n.pt') # loading pretrain weightsn
    model.train(data='dataset/MCPv4-5i/data.yaml',
                cache=False,
                imgsz=640,
                epochs=250,
                batch=16,
                close_mosaic=10,
                workers=4, # Windows下出现莫名其妙卡主的情况可以尝试把workers设置为0
                # device='0,1',
                optimizer='SGD', # using SGD
                # patience=50, # set 0 to close earlystop.
                resume=True, # 断点续训,YOLO初始化时选择last.pt
                # amp=False, # close amp
                # fraction=0.2,
                project='runs/MCP4-5/train',
                name='yolov6',
                )
