# SARB Prototype Lab

一个可本地运行的前端/后端课程项目，用于验证部分标签多标签图像识别中自适应高斯混合原型估计的机制。系统比较 KMeans、正则化 GMM 与自适应 GMM，并通过主成分投影展示样本和类别原型的位置。

> 本项目完成的是论文中的受控特征实验与系统演示，不冒充已经完成 MS-COCO 端到端训练。系统中出现的公开 SARB 指标只用于论文文献对照，不作为本项目实测结果。

![系统界面](docs/screenshot.png)

## 功能

- 运行论文使用的 12 维、四分量、不等权、各向异性混合分布实验。
- 比较 KMeans、GMM（`reg_covar=0.01`）、GMM（`reg_covar=0.05`）和自适应流程。
- 用匈牙利匹配后的原型均值 RMSE 评估估计结果。
- 显示四种样本量下的平均 RMSE 和 GMM 相对变化。
- 上传 CSV 特征文件，展示 KMeans、GMM 和自适应流程得到的原型位置。
- 导出最近一次实验的 JSON 结果。
- 所有页面资源本地提供，不需要账号或 API Key。

## 快速开始

要求 Python 3.10 或更高版本。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

浏览器打开：

```text
http://127.0.0.1:8000
```

系统启动后会自动运行一次演示实验。

## CSV 数据格式

示例文件位于 `sample_data/demo_features.csv`。推荐列结构：

```csv
id,feature_1,feature_2,feature_3,cluster
1,0.12,-0.84,0.35,0
2,1.05,0.62,-0.27,1
```

- `feature_*` 或任意其他数值列作为特征。
- `id`、`index`、`sample_id` 会被忽略。
- `cluster`、`label` 或 `class` 作为可选的已知类别，只用于点的颜色显示。
- 数据没有生成均值时，系统不会计算原型 RMSE。
- 演示限制为最多 5000 行、64 个特征列。

## 复现论文受控实验

论文表 1 使用 40 次随机重复。运行：

```powershell
python scripts/run_controlled_experiment.py --repeats 40
```

结果写入：

```text
results/prototype_rmse.csv
results/controlled_experiment.json
```

重新生成示例数据：

```powershell
python scripts/make_sample_data.py
```

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试覆盖合成分布、KMeans/GMM/自适应拟合、受控实验摘要、本地服务健康检查和 API 实验请求。

## API

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/api/health` | 本地服务状态 |
| GET | `/api/defaults` | 默认实验参数 |
| POST | `/api/experiment` | 运行内置受控实验 |
| POST | `/api/cluster` | 分析上传的数值特征 |

示例：

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/experiment `
  -H "Content-Type: application/json" `
  -d '{"sample_sizes":[100,200],"repeats":2}'
```

## 项目结构

```text
sarb-prototype-lab/
├─ app.py                        本地 HTTP 服务与 API
├─ sarb_lab/
│  ├─ synthetic.py               不等权、各向异性混合分布
│  ├─ clustering.py              KMeans、GMM 与自适应退路
│  └─ experiment.py              受控实验和 CSV 聚类
├─ web/
│  ├─ index.html                 页面结构
│  ├─ styles.css                 响应式界面
│  ├─ app.js                     交互、绘图与 CSV 解析
│  └─ vendor/lucide.min.js       本地图标资源
├─ scripts/
│  ├─ run_controlled_experiment.py
│  └─ make_sample_data.py
├─ sample_data/demo_features.csv
├─ tests/test_clustering.py
├─ results/
└─ docs/
```

## 与论文的关系

论文提出将 SARB 的 KMeans 原型替换为带正则化和退路机制的自适应 GMM，并加入类别感知的部分监督对比学习。本项目实现并验证的是其中可独立检验的原型估计部分：

1. 对不同样本量运行 KMeans 和正则化 GMM。
2. 在样本不足时让自适应流程退回 KMeans。
3. 用真实生成均值计算匹配后的原型 RMSE。
4. 通过 PCA 展示样本及三种方法的原型位置。

完整 SARB 训练、ResNet-101 骨干、类别特定表征、ILRB、PLRB 和部分监督对比损失属于后续端到端实验范围，本仓库不将未执行的结果写成结论。

## 上传 GitHub

```powershell
cd sarb-prototype-lab
git init
git branch -M main
git add .
git commit -m "Complete SARB prototype lab"
git remote add origin https://github.com/你的用户名/仓库名.git
git push -u origin main
```

上传后在论文封面的 GitHub 地址中填写该仓库，并另录一个不超过 1 分钟的演示视频。视频操作顺序见 `docs/demo-script.md`。

## License

MIT License。
