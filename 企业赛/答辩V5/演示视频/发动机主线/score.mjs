export const SCORE = [
  {
    "start": 0,
    "frames": 376,
    "title": "一台发动机，什么时候该换预测模型？",
    "beat": {
      "switch": 0.76,
      "high": 3.4,
      "late": 5.24,
      "title": 6.28,
      "train": 9.24,
      "release": 11.56
    }
  },
  {
    "start": 376,
    "frames": 571,
    "title": "先找出哪个工况开始失准",
    "beat": {
      "sample": 1.44,
      "two": 4.48,
      "fixed": 6.4,
      "now": 9.84,
      "groups": 14.08,
      "bad": 16.24,
      "avg": 17.92
    }
  },
  {
    "start": 947,
    "frames": 483,
    "title": "千问选训练方案，小模型负责预测",
    "beat": {
      "weak": 0.48,
      "plan": 2.72,
      "summary": 3.68,
      "actions": 4.64,
      "fit": 6.8,
      "half": 9.28,
      "small": 9.92,
      "ckpt": 11.84,
      "candidate": 15.2
    }
  },
  {
    "start": 1430,
    "frames": 580,
    "title": "训练时就算出部署会采用的修正",
    "beat": {
      "question": 0.8,
      "suggest": 3.6,
      "twenty": 5.04,
      "deploy": 6.32,
      "ten": 7.6,
      "why": 10.16,
      "both": 13.2,
      "real": 14.8,
      "sixty": 16.48,
      "tail": 17.6
    }
  },
  {
    "start": 2010,
    "frames": 635,
    "title": "同一条流程，为何要分三种修正？",
    "beat": {
      "task": 1.04,
      "gas": 2.48,
      "raw": 4.88,
      "dyn": 5.84,
      "clash": 8.8,
      "lower": 9.76,
      "bearing": 11.12,
      "cut": 12.64,
      "run": 14.64,
      "end": 17.323,
      "enough": 18.603,
      "apply": 19.883
    }
  },
  {
    "start": 2645,
    "frames": 538,
    "title": "两轮真实记录，看谁能接班",
    "beat": {
      "who": 0.88,
      "three": 3.04,
      "batch": 5.12,
      "overall": 6.8,
      "worst": 7.92,
      "approve": 9.84,
      "four": 10.64,
      "history": 11.92,
      "retest": 14.064,
      "worse": 14.864,
      "block": 15.504,
      "keep": 16.784
    }
  },
  {
    "start": 3183,
    "frames": 758,
    "title": "相同预算下，改善体现在哪里？",
    "beat": {
      "budget": 3.44,
      "only": 4.64,
      "min": 7.84,
      "avg": 9.36,
      "before": 10.96,
      "after": 12.48,
      "platform": 14.0,
      "calls": 17.04,
      "cost": 19.865,
      "half": 20.825,
      "tie": 22.985
    }
  }
];
export const CUES = [
  {
    "startMs": 360,
    "endMs": 1480,
    "text": "发动机换了工况，"
  },
  {
    "startMs": 1640,
    "endMs": 4120,
    "text": "如果模型把剩余寿命估得太长，"
  },
  {
    "startMs": 4280,
    "endMs": 5560,
    "text": "检修就可能排晚。"
  },
  {
    "startMs": 5880,
    "endMs": 8280,
    "text": "我们的智续引擎，要回答两个问题。"
  },
  {
    "startMs": 8520,
    "endMs": 9960,
    "text": "模型该怎么更新？"
  },
  {
    "startMs": 10200,
    "endMs": 12200,
    "text": "更新以后，凭什么让它接班？"
  },
  {
    "startMs": 12853,
    "endMs": 14853,
    "text": "先看这一轮新拿到的数据。"
  },
  {
    "startMs": 15493,
    "endMs": 18453,
    "text": "同一批样本，我们用两个模型各算一次。"
  },
  {
    "startMs": 18693,
    "endMs": 21893,
    "text": "跟最初固定的模型比，看长期有没有进步。"
  },
  {
    "startMs": 22133,
    "endMs": 25253,
    "text": "跟正在用的模型比，看这次更新值不值。"
  },
  {
    "startMs": 25733,
    "endMs": 27893,
    "text": "发动机还要按工况拆开看。"
  },
  {
    "startMs": 28053,
    "endMs": 31253,
    "text": "否则，一个工况误差变大，可能被平均数盖住。"
  },
  {
    "startMs": 31727,
    "endMs": 33887,
    "text": "找到薄弱工况，就有了训练的方向。"
  },
  {
    "startMs": 34287,
    "endMs": 35887,
    "text": "通义千问读诊断摘要，"
  },
  {
    "startMs": 35967,
    "endMs": 37567,
    "text": "从允许的动作里选方案。"
  },
  {
    "startMs": 37727,
    "endMs": 41247,
    "text": "例如，重新拟合寿命修正层，学习率用半档。"
  },
  {
    "startMs": 41487,
    "endMs": 44447,
    "text": "小模型按这个方案，从当前检查点接着训练。"
  },
  {
    "startMs": 44687,
    "endMs": 47327,
    "text": "这样得到的，只是一个等待复测的候选模型。"
  },
  {
    "startMs": 47827,
    "endMs": 50067,
    "text": "这个候选该学什么？看一个例子。"
  },
  {
    "startMs": 50467,
    "endMs": 53427,
    "text": "假设模型建议把发动机寿命延长二十个循环。"
  },
  {
    "startMs": 53747,
    "endMs": 55987,
    "text": "按部署规则，实际只加十个。"
  },
  {
    "startMs": 56387,
    "endMs": 59747,
    "text": "如果训练只看二十，优化的目标就和使用时错开了。"
  },
  {
    "startMs": 59987,
    "endMs": 62947,
    "text": "所以，训练同时衡量原始修正和实际修正。"
  },
  {
    "startMs": 63506,
    "endMs": 66706,
    "text": "后者占六成，两侧的大误差都加重惩罚。"
  },
  {
    "startMs": 67160,
    "endMs": 69240,
    "text": "换一个任务，需要防的错也变了。"
  },
  {
    "startMs": 69480,
    "endMs": 73640,
    "text": "识别气体时，我们对照传感器的原始读数和变化趋势。"
  },
  {
    "startMs": 73880,
    "endMs": 77880,
    "text": "两路线索对气体类别意见相左，就降低趋势的权重。"
  },
  {
    "startMs": 78120,
    "endMs": 82200,
    "text": "预测轴承寿命时，记录停了，轴承却可能还在转。"
  },
  {
    "startMs": 82483,
    "endMs": 85363,
    "text": "所以先检查样本是否覆盖真实寿命末端。"
  },
  {
    "startMs": 85603,
    "endMs": 87843,
    "text": "末端证据够了，才启用寿命校正。"
  },
  {
    "startMs": 88327,
    "endMs": 91047,
    "text": "训练结束，谁来决定上线？看两轮真实记录。"
  },
  {
    "startMs": 91207,
    "endMs": 94327,
    "text": "第三轮，候选和当前模型在同一批样本上复测。"
  },
  {
    "startMs": 94567,
    "endMs": 97367,
    "text": "候选的整体误差下降，最差工况也改善了。"
  },
  {
    "startMs": 97607,
    "endMs": 98647,
    "text": "程序准许替换。"
  },
  {
    "startMs": 98807,
    "endMs": 100887,
    "text": "第四轮，千问建议退回历史模型。"
  },
  {
    "startMs": 101351,
    "endMs": 103591,
    "text": "可历史模型在当轮样本上的误差更大，"
  },
  {
    "startMs": 103671,
    "endMs": 105751,
    "text": "没过门槛。系统保留当前模型。"
  },
  {
    "startMs": 106260,
    "endMs": 110420,
    "text": "最后看效果。先固定数据、控制器和十轮训练预算，"
  },
  {
    "startMs": 110740,
    "endMs": 112340,
    "text": "只换发动机的训练方法。"
  },
  {
    "startMs": 112740,
    "endMs": 116340,
    "text": "取每条实验流表现最差的一轮，再求平均，"
  },
  {
    "startMs": 116500,
    "endMs": 119780,
    "text": "收益从负百分之二点一改善到负百分之零点四三。"
  },
  {
    "startMs": 120100,
    "endMs": 123620,
    "text": "再看整套系统，两组各调用控制模型四十次。"
  },
  {
    "startMs": 124045,
    "endMs": 127725,
    "text": "发动机对大误差惩罚更重的指数总代价，下降了约一半。"
  },
  {
    "startMs": 128205,
    "endMs": 129965,
    "text": "气体和轴承的终点指标持平。"
  }
];
