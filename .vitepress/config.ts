import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'LLaMA-Factory 源码解析',
  description: '一站式 LLM 微调平台——SFT、RLHF、DPO 与多后端训练深度剖析',
  base: '/',
  lang: 'zh-CN',
  head: [
    ['link', { rel: 'icon', href: '/logo.png' }]
  ],
  themeConfig: {
    logo: { src: '/logo.png', alt: 'LLaMA-Factory' },
    nav: [
      { text: '首页', link: '/' },
      { text: '开始阅读', link: '/chapters/01-overview' }
    ],
    sidebar: [
      {
        text: '第一部分：概览与架构',
        items: [
          { text: '第1章 项目概述', link: '/chapters/01-overview' },
          { text: '第2章 仓库结构', link: '/chapters/02-repo-structure' },
          { text: '第3章 架构设计', link: '/chapters/03-architecture-design' }
        ]
      },
      {
        text: '第二部分：模型与数据',
        items: [
          { text: '第4章 模型加载器', link: '/chapters/04-model-loader' },
          { text: '第5章 数据集处理', link: '/chapters/05-dataset-processing' },
          { text: '第6章 数据管道', link: '/chapters/06-data-pipeline' }
        ]
      },
      {
        text: '第三部分：训练方法',
        items: [
          { text: '第7章 SFT 训练器', link: '/chapters/07-sft-trainer' },
          { text: '第8章 奖励模型', link: '/chapters/08-reward-model' },
          { text: '第9章 PPO 训练器', link: '/chapters/09-ppo-trainer' },
          { text: '第10章 DPO 训练器', link: '/chapters/10-dpo-trainer' },
          { text: '第11章 KTO 与 ORPO', link: '/chapters/11-kto-orpo' }
        ]
      },
      {
        text: '第四部分：高效训练',
        items: [
          { text: '第12章 LoRA 适配器', link: '/chapters/12-lora-adapter' },
          { text: '第13章 QLoRA 量化', link: '/chapters/13-qlora-quantization' },
          { text: '第14章 FSDP 与 DeepSpeed', link: '/chapters/14-fsdp-deepspeed' }
        ]
      },
      {
        text: '第五部分：推理与部署',
        items: [
          { text: '第15章 vLLM 推理', link: '/chapters/15-vllm-inference' },
          { text: '第16章 Web UI', link: '/chapters/16-webui' },
          { text: '第17章 CLI 与 API', link: '/chapters/17-cli-api' }
        ]
      },
      {
        text: '第六部分：评估与导出',
        items: [
          { text: '第18章 模型评估', link: '/chapters/18-evaluation' },
          { text: '第19章 导出与合并', link: '/chapters/19-export-merge' },
          { text: '第20章 多模态支持', link: '/chapters/20-multi-modal' }
        ]
      },
      {
        text: '附录',
        items: [
          { text: '附录A 阅读路径', link: '/chapters/appendix-a-reading-path' },
          { text: '附录B API 参考', link: '/chapters/appendix-b-api-reference' },
          { text: '附录C 术语表', link: '/chapters/appendix-c-glossary' }
        ]
      }
    ],
    outline: {
      level: [2, 3],
      label: '页面导航'
    },
    footer: {
      message: '基于 LLaMA-Factory 开源项目的源码解析',
      copyright: 'Copyright © 2024-2026'
    },
    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
          modal: {
            noResultsText: '无法找到相关结果',
            resetButtonTitle: '清除查询条件',
            footer: { selectText: '选择', navigateText: '切换' }
          }
        }
      }
    },
    docFooter: {
      prev: '上一章',
      next: '下一章'
    }
  }
})
