import os

#! pip install tenacity

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
import base64
def read_image_base64(img_path):
    with open(img_path,"rb") as img_data:
        img_base64=base64.b64encode(img_data.read()).decode("utf-8")
    return img_base64
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)
from langchain.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate, MessagesPlaceholder
from langchain.schema.messages import HumanMessage, AIMessage
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatMessagePromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List,Optional
class InvoiceItem(BaseModel):
    description: str = Field(..., description="description of the item")
    quantity: Optional[float] = Field(None, description="quantity of the item")
    unit_price: Optional[float] = Field(None, description="unit price of the item")
    taxes: Optional[float] = Field(None, description="taxes of the item")
class InvoiceData(BaseModel):
    buyer_Name: str = Field(..., description="name of the buyer in the invoice")
    invoice_date: str = Field(..., description="date of the invoice in the invoice")
    items: List[InvoiceItem] = Field(..., description="data of the items in the invoice")

parser = PydanticOutputParser(pydantic_object=InvoiceData)
exmaples=[
    {
        "invoice_img": read_image_base64("data/invoices/2.jpeg"),
        "invoice_data":
        InvoiceData(
            buyer_Name="Deco Addict",
            invoice_date="04-04-2015",
            items=[
                InvoiceItem(
                    description="Resturant",
                    taxes=0.2
                    ),
                    InvoiceItem(
                        description="Architecte Principal (Facturation sur Feuiles de Temps)",
                        taxes=0.2
                        ),
                        InvoiceItem(
                            description="Armoire avec portes",
                            taxes=0.1
                            ),
                            InvoiceItem(
                                description="Bureau personnalisable",
                                taxes=0.2
                                ),
                                InvoiceItem(
                                    description="Logiciel de conception de bureau",
                                    taxes=0.2
                                    ),
                                    InvoiceItem(
                                        description="Bureau d` angle avec siege a` gauche",
                                        taxes=0.2
                                        ),
                                        InvoiceItem(
                                            description="combinasion de bureau",
                                            taxes=0.1
                                            )
                                            ]
                                            ).model_dump_json()
                                            }
                                            ]
                                            
                                            
examole_ground_truth=InvoiceData(
    buyer_Name="Deco Addict",
    invoice_date="04-04-2015",
    items=[
      InvoiceItem(
            description="Resturant",
        taxes=0.2
      ),
      InvoiceItem(
            description="Architecte Principal (Facturation sur Feuiles de Temps)",
        taxes=0.2
      ),
      InvoiceItem(
            description="Armoire avec portes",
        taxes=0.1
      ),
      InvoiceItem(
            description="Bureau personnalisable",
        taxes=0.2
      ),
      InvoiceItem(
            description="Logiciel de conception de bureau",
        taxes=0.2
      ),
      InvoiceItem(
            description="Bureau d` angle avec siege a` gauche",
        taxes=0.2
      ),
      InvoiceItem(
            description="combinasion de bureau",
        taxes=0.1
      )
 ]
).model_dump_json()

few_shot_example_prompt = ChatPromptTemplate.from_messages(
   [
        {
            "role": "user",
            "content": [
                {
                    "type": "media",          # ✅ FIXED
                    "mime_type": "image/jpeg",
                    "data": "{invoice_img}"
                }
            ]
        },
        (
            "assistant", "{invoice_data}"
        )
   ]
)
few_shot_prompt=FewShotChatMessagePromptTemplate(
    example_prompt=few_shot_example_prompt,
    examples=exmaples
)
for msg in few_shot_prompt.invoke({}).to_messages() :
    msg.pretty_print()
msgsTemplate = ChatPromptTemplate.from_messages([
    ("system", """
     Extract data from this invoice
     follow this output instructions {output_schema}
    """),
    few_shot_prompt,
    {
        "role": "user",
        "content": [
            {
                "type": "media",
                "mime_type": "image/jpeg",
                "data": "{image_data}"
            }
        ]
    }
]).partial(output_schema=parser.get_format_instructions())

pipeline = msgsTemplate | llm | parser

def get_invoice_data(img_path: str):
    with open(img_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    output = pipeline.invoke({"image_data": image_b64})
    return output


if __name__ == "__main__":
    print(get_invoice_data("data/invoices/2.jpeg"))
