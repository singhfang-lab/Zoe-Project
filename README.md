# Zoe

主人的个人智能体，在 [Omi 开源代码](https://github.com/BasedHardware/omi)（MIT）基础上开发。

- `docs/`：场景、第一阶段需求与验收标准、架构与技术选择（2026-12-13 讨论稿）。
- `eval/`：第 1 步的实测工具，见 [eval/README.md](eval/README.md)。
- `UPSTREAM_OMI_COMMIT`：开发所基于的 Omi 上游提交。Omi 源码目前不在本仓库里，取法：
  ```bash
  git clone --filter=blob:none https://github.com/BasedHardware/omi.git omi
  git -C omi checkout "$(cat UPSTREAM_OMI_COMMIT)"
  ```

## 进度

1. 先实测，不写功能 ← 现在在这
2. 记录
3. 随口问
4. 长谈
5. 翻译
6. 收尾
