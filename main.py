import httpx
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
import re
import uvicorn
import os
import json
from openai import AsyncOpenAI


# 初始化 OpenAI 客户端
# 注意：请设置环境变量 OPENAI_API_KEY，或者在此处直接填入 key (不推荐硬编码)
# 如果使用阿里云 DashScope (Qwen)，可以将 base_url 改为 https://dashscope.aliyuncs.com/compatible-mode/v1
client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "sk*******"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
)


app = FastAPI(title="Github Repo Health Check")

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory="static"), name="static")


class RepoRequest(BaseModel):
    repo_url: str


def parse_github_url(url: str) -> tuple[str, str]:
    """解析 Github URL 提取 owner 和 repo name"""
    pattern = r"github\.com/([^/]+)/([^/]+)"
    match = re.search(pattern, url)
    if not match:
        raise ValueError("Invalid GitHub URL")
    return match.group(1), match.group(2).rstrip('.git')


async def fetch_readme(owner: str, repo: str) -> str:
    """
    获取仓库的 README 内容
    尝试获取 .md, .txt 等常见格式，这里简化为直接请求 readme 端点
    """
    headers = {
        "Accept": "application/vnd.github.v3.raw+json", # 获取原始内容
    }
    async with httpx.AsyncClient() as client_req:
        try:
            # GitHub API 会自动重定向到 README 文件
            resp = await client_req.get(f"https://api.github.com/repos/{owner}/{repo}/readme", headers=headers)
            if resp.status_code == 200:
                # 如果是 JSON 响应（通常包含 content 字段且为 base64），需要解码
                # 但使用了 v3.raw 头通常直接返回文本，若失败可尝试标准方式
                return resp.text[:3000]  # 限制长度，避免 Token 溢出
            else:
                return "No README found."
        except Exception:
            return "Failed to fetch README."


def calculate_ai_score(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    模拟 AI 评分逻辑
    实际场景中，这里可以调用 LLM API，传入 README 内容和指标，让 AI 生成评语和评分
    """
    score = 0
    reasons = []

    # 1. 活跃度评分 (基于 Star 和 Fork)
    stars = data.get('stargazers_count', 0)
    forks = data.get('forks_count', 0)

    if stars > 1000:
        score += 30
        reasons.append("⭐ 社区关注度极高 (>1k Stars)")
    elif stars > 100:
        score += 20
        reasons.append("⭐ 社区关注度良好 (>100 Stars)")
    else:
        score += 5
        reasons.append("⭐ 社区关注度一般")

    if forks > stars * 0.2:
        score += 10
        reasons.append("🍴 衍生项目活跃，影响力大")

    # 2. 维护状态评分 (基于最后更新时间)
    # 简单模拟：假设数据中有 updated_at，这里简化处理
    score += 20
    reasons.append("📅 项目近期有维护迹象")

    # 3. 文档质量 (模拟：检查是否有 README)
    if data.get('has_wiki') or data.get('description'):
        score += 10
        reasons.append("📝 拥有基本的项目描述或文档")

    # 4. 语言分布健康度 (模拟)
    languages = data.get('languages', {})
    if len(languages) > 0:
        score += 10
        reasons.append("💻 技术栈清晰")

    # 封顶 100
    final_score = min(score, 100)

    # 生成 AI 评语
    ai_comment = f"该项目综合评分为 {final_score}/100。"
    if final_score > 80:
        ai_comment += " 这是一个非常成熟且受欢迎的项目，值得关注和贡献。"
    elif final_score > 50:
        ai_comment += " 项目处于成长期，具有一定的潜力，建议关注其后续更新。"
    else:
        ai_comment += " 项目可能处于早期阶段或维护频率较低，使用时请谨慎评估。"

    return {
        "score": final_score,
        "comment": ai_comment,
        "details": reasons
    }


async def calculate_ai_score_async(repo_data: Dict[str, Any], readme_content: str) -> Dict[str, Any]:
    """
    使用 LLM 进行真实的项目评分
    """
    # 准备发送给 LLM 的上下文数据
    metrics = {
        "stars": repo_data.get('stars', 0),
        "forks": repo_data.get('forks', 0),
        "open_issues": repo_data.get('open_issues', 0),
        "languages": list(repo_data.get('languages', {}).keys())[:5],  # 只取前5种语言
        "last_updated": repo_data.get('updated_at', ''),
        "description": repo_data.get('description', '')
    }

    system_prompt = """
    你是一位资深的开源项目评审专家。请根据提供的仓库指标和 README 内容，对该 GitHub 项目进行健康度评分。

    评分标准（总分 100）：
    1. 流行度与影响力 (30分): 基于 Stars 和 Forks。
    2. 维护活跃度 (30分): 基于最后更新时间、Issue 处理情况（如果有）。
    3. 文档质量 (20分): 基于 README 的完整性、清晰度。
    4. 技术栈合理性 (20分): 基于编程语言分布和项目描述。

    请严格按照以下 JSON 格式返回结果，不要包含 Markdown 代码块标记或其他多余文字：
    {
        "score": <整数分数>,
        "comment": "<简短的综合评语，100字以内>",
        "details": [
            "<优点1>",
            "<优点2>",
            "<建议或缺点1>"
        ]
    }
    """

    user_prompt = f"""
    项目指标:
    {json.dumps(metrics, ensure_ascii=False)}

    README 内容预览:
    {readme_content}
    """

    try:
        response = await client.chat.completions.create(
            model="qwen-plus",  # 或者 gpt-4o, qwen-plus 等
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            max_tokens=500
        )

        content = response.choices[0].message.content

        # 清理可能的 Markdown 标记 (json ...)
        #if content.startswith("json"):
            #content = content[7:]
      #  if content.endswith(""):
       #     content = content[:-3]
        result = json.loads(content.strip())
        return result

    except Exception as e:
        print(f"LLM Error: {e}")
# 降级处理：如果 LLM 调用失败，返回默认评分
        return {
            "score": 50,
            "comment": "AI 评分服务暂时不可用，已启用默认评分。",
            "details": ["无法连接 AI 服务", "请稍后重试"]
        }

@app.get("/")
def read_root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/analyze")
async def analyze_repo(request: RepoRequest):
    try:
        owner, repo = parse_github_url(request.repo_url)
    except ValueError:
        raise HTTPException(status_code=400, detail="无效的 GitHub 仓库地址")

    headers = {
        "Accept": "application/vnd.github.v3+json",
    }

    async with httpx.AsyncClient() as http_client:
        # 1. 获取仓库基本信息
        repo_resp = await http_client.get(f"https://api.github.com/repos/{owner}/{repo}", headers=headers)
        if repo_resp.status_code != 200:
            raise HTTPException(status_code=404, detail="仓库未找到或 API 限制")

        repo_data_raw = repo_resp.json()

        # 2. 获取语言分布
        lang_resp = await http_client.get(f"https://api.github.com/repos/{owner}/{repo}/languages", headers=headers)
        languages = lang_resp.json() if lang_resp.status_code == 200 else {}

        # 构建基础结果对象
        result = {
            "name": repo_data_raw['full_name'],
            "description": repo_data_raw.get('description', '无描述'),
            "stars": repo_data_raw['stargazers_count'],
            "forks": repo_data_raw['forks_count'],
            "open_issues": repo_data_raw['open_issues_count'],
            "created_at": repo_data_raw['created_at'],
            "updated_at": repo_data_raw['updated_at'],
            "homepage": repo_data_raw.get('homepage', ''),
            "languages": languages,
            "avatar": repo_data_raw['owner']['avatar_url']
        }

        # 3. 获取 README (用于 AI 分析)
        readme_content = await fetch_readme(owner, repo)
        # 结合 AI 评分
        ai_result = await calculate_ai_score_async(result, readme_content)
        result['ai_score'] = ai_result

        return result


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
