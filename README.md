# pymol_script
## 展示CDPKit探测的相互作用
### 1. 用CDPKit脚本`gen_ia_ph4s.py`获得基于结构的相互作用药效团模型
```bash
cd example
python gen_ia_ph4s.py -r 3n7s_wet.pdb -l 3n7s_ligand.sdf -o 3n7s_intact.pml -i 3n7s_intact.txt
```

### 2. 用pymol读入数据,设置Maestro预设风格
```PYMOL
cd example
load 3n7s_wet.pdb,prot
load 3n7s_ligand.sdf,lig
run apply_maestro_style.py
apply_style prot,lig
```
### 3. 根据CDPKit的药效团模型，展示蛋白-配体相互作用
```PYMOL
ms_cdpkit 3n7s_intact.pml
```

## 展示CDPKit药效团模型： 直接生成PYMOL Session文件

```bash
pymol/bin/python ph4_session_build.py \
3n7s_wet.pdb 3n7s_ligand.sdf 3n7s_intact.pml 3n7s_intact_session.pse
```

## 在Pymol里展示药效团模型

```bash
load 3n7s_wet.pdb,prot
load 3n7s_ligand.sdf,lig
# 使用run命令，无参数导入药效团
run build_ph4_model.py 
# 或者不带run，使用参数导入指定的药效团
build_ph4_model.py 3n7s_intact.pml prot, lig
```
