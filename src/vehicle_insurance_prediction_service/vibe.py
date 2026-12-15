"""Independent, opt-in estimate for the same validated customer as /api/predict."""
import asyncio
import os
import re
from decimal import Decimal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .inference import Customer

router = APIRouter()
_pending = asyncio.Semaphore(2)

SYSTEM_PROMPT = """Ты участвуешь в учебной демонстрации Insurance Cross Selling, Kaggle Playground S4E7.
Клиент страховой компании получает предложение автострахования. Оцени вероятность
Response=1: клиент заинтересуется предложением. Response=0 означает отсутствие интереса.
Это не вероятность аварии, одобрения полиса или фактической покупки.
Оцени конкретный профиль. Сначала проверь Previously_Insured: если уже есть полис,
интерес к дублирующему предложению в этой выборке крайне редок даже при повреждениях.
Если полиса нет, отдельно учти Vehicle_Damage: без истории повреждений отклик редок,
а с повреждениями заметно выше. Среди незастрахованных с повреждениями учти
возраст машины и клиента: у новых машин в этой группе отклик обычно ниже.
Это тенденции в учебных данных, а не жёсткие правила. Оцени величину самостоятельно.
В сообщении пользователя ровно одна анкета в JSON:
Gender — пол клиента, Male или Female.
Age — возраст клиента в полных годах.
Driving_License — наличие водительских прав, 1 есть, 0 нет.
Region_Code — анонимный код региона. Это категория, не порядковый номер и не код российского региона.
Previously_Insured — у клиента уже есть автостраховка, 1 да, 0 нет.
Vehicle_Age — возраст автомобиля: < 1 Year до года, 1-2 Year от года до двух, > 2 Years старше двух.
Vehicle_Damage — были ли у автомобиля повреждения в прошлом, Yes да, No нет.
Annual_Premium — годовая страховая премия в единицах датасета. Это не доход клиента и не цена машины.
Policy_Sales_Channel — анонимный код канала контакта с клиентом. Не придумывай название или порядок каналов.
Vintage — сколько дней клиент сотрудничает с компанией, это не стаж вождения.
Дай независимую субъективную оценку по сочетанию признаков. Не придумывай отсутствующие данные.
Верни только одно десятичное число от 0 до 1 включительно с точкой, до четырёх знаков после точки.
Никаких слов, процентов, кавычек, Markdown, JSON-объектов или объяснений."""


class Estimate(BaseModel):
    probability: float = Field(ge=0, le=1)


def parse_score(content):
    if not isinstance(content, str) or not re.fullmatch(r'(?:0|1)(?:\.\d{1,12})?', content.strip(), re.ASCII):
        raise ValueError('Expected a single decimal')
    score = Decimal(content.strip())
    if score > 1:
        raise ValueError('Out of range')
    return float(score)


@router.post('/api/vibe', response_model=Estimate, summary='Экспериментальная оценка LLM')
async def vibe(customer: Customer):
    url = os.getenv('VIBE_URL')
    model = os.getenv('VIBE_MODEL')
    if not url or not model:
        raise HTTPException(503, 'LLM не подключена.')
    if _pending.locked():
        raise HTTPException(429, 'LLM занята.')
    import httpx
    headers = {}
    if token := os.getenv('VIBE_API_KEY'):
        headers['Authorization'] = 'Bearer ' + token
    payload = {
        'model': model, 'temperature': 0.2, 'max_tokens': 32,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': customer.model_dump_json()},
        ],
    }
    try:
        async with _pending, asyncio.timeout(10), httpx.AsyncClient(timeout=10, trust_env=False) as client:
            response = await client.post(url, headers=headers, json=payload)
            if response.status_code == 429:
                raise HTTPException(429, 'LLM занята.')
            response.raise_for_status()
            content = response.json()['choices'][0]['message']['content']
            return Estimate(probability=parse_score(content))
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(504, 'Истекло время ожидания LLM.') from exc
    except (httpx.HTTPError, ValueError, TypeError, IndexError, KeyError) as exc:
        raise HTTPException(502, 'Не удалось получить число от LLM.') from exc
