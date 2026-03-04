from __future__ import annotations

import io
import json
import os
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import chardet
import pandas as pd

from .debug_log import DebugLogger


_logger = DebugLogger().get_logger()


class DataReader:
    """通用数据读取工具类（静态方法）

    功能：
    - 自动检测文本类文件编码（csv/txt/json）
    - 读取 csv / txt / json / xlsx
    - 支持列选择（列名或列索引）
    
    说明：
    - 列选择 `columns` 可传入列名列表或列索引列表。
    - Excel 默认第一行是列名（header=0）。
    - 返回类型：
      - csv/xlsx：`pandas.DataFrame`
      - txt：`List[str]`（默认按行），或 `str`（as_text=True）
      - json：Python 对象（dict/list/primitive），或 `pandas.DataFrame`（as_dataframe=True）
    """

    # -------- 基础能力 -------- #
    @staticmethod
    def detect_encoding(file_path: str, sample_size: int = 65536, default: str = "utf-8") -> str:
        """检测文本文件编码。

        Args:
            file_path: 文件路径
            sample_size: 采样字节数
            default: 检测失败时的默认编码
        """
        try:
            with open(file_path, "rb") as f:
                raw = f.read(sample_size)
            result = chardet.detect(raw or b"")
            encoding = result.get("encoding") or default
            # 某些情况下 chardet 返回如 'ascii'，对于中文场景更稳妥地回退到 utf-8
            if encoding.lower() in {"ascii", "us-ascii", "None"}:
                return default
            return encoding
        except Exception as exc:
            _logger.warning(f"编码检测失败，使用默认编码 {default}. file={file_path}. err={exc}")
            return default

    @staticmethod
    def _normalize_columns(
        df: pd.DataFrame, columns: Optional[Union[Sequence[str], Sequence[int]]]
    ) -> pd.DataFrame:
        if columns is None:
            return df
        # 允许列名或列索引
        try:
            return df.loc[:, columns]
        except Exception:
            # 如果传了索引但失败，尝试用 iloc
            if all(isinstance(c, int) for c in columns):
                return df.iloc[:, list(columns)]
            raise

    # -------- CSV -------- #
    @staticmethod
    def read_csv(
        file_path: str,
        columns: Optional[Union[Sequence[str], Sequence[int]]] = None,
        encoding: Optional[str] = None,
        sep: str = ",",
        header: Union[int, str, None] = "infer",
        dtype: Optional[Union[str, dict]] = None,
        nrows: Optional[int] = None,
        na_values: Optional[Union[str, List[str]]] = None,
        keep_default_na: bool = True,
        parse_dates: Optional[Union[List[str], List[int], dict]] = None,
        date_parser: Optional[Any] = None,
        engine: Optional[str] = "python",
        on_bad_lines: Optional[str] = None,
    ) -> pd.DataFrame:
        """读取 CSV 为 DataFrame，支持自动编码检测与列筛选。"""
        enc = encoding or DataReader.detect_encoding(file_path)
        read_kwargs = dict(
            filepath_or_buffer=file_path,
            sep=sep,
            header=header,
            dtype=dtype,
            nrows=nrows,
            na_values=na_values,
            keep_default_na=keep_default_na,
            parse_dates=parse_dates,
            date_parser=date_parser,
            engine=engine,
            encoding=enc,
        )
        if on_bad_lines is not None:
            # pandas >= 1.3 支持 on_bad_lines
            read_kwargs["on_bad_lines"] = on_bad_lines

        try:
            # 如果传入 columns，优先用 usecols，可以避免读取无关列
            if columns is not None:
                read_kwargs["usecols"] = columns
            df = pd.read_csv(**read_kwargs)
        except UnicodeDecodeError:
            # 回退到更宽松的 latin-1
            _logger.warning(
                f"使用编码 {enc} 读取失败，尝试 latin-1。file={file_path}"
            )
            read_kwargs["encoding"] = "latin-1"
            df = pd.read_csv(**read_kwargs)

        # 若未通过 usecols 提前筛选，再做一次筛列
        if columns is not None and "usecols" not in read_kwargs:
            df = DataReader._normalize_columns(df, columns)
        return df

    # -------- TXT -------- #
    @staticmethod
    def read_txt(
        file_path: str,
        encoding: Optional[str] = None,
        as_text: bool = False,
        strip: bool = True,
        skip_empty: bool = True,
    ) -> Union[str, List[str]]:
        """读取 TXT 文件。

        - 默认返回按行的 `List[str]`
        - `as_text=True` 时返回整个文本 `str`
        """
        enc = encoding or DataReader.detect_encoding(file_path)
        try:
            with open(file_path, "r", encoding=enc) as f:
                content = f.read()
        except UnicodeDecodeError:
            _logger.warning(
                f"使用编码 {enc} 读取失败，尝试 latin-1。file={file_path}"
            )
            with open(file_path, "r", encoding="latin-1") as f:
                content = f.read()

        if as_text:
            return content

        lines = content.splitlines()
        if strip:
            lines = [line.strip() for line in lines]
        if skip_empty:
            lines = [line for line in lines if line]
        return lines

    # -------- JSON -------- #
    @staticmethod
    def read_json(
        file_path: str,
        encoding: Optional[str] = None,
        as_dataframe: bool = False,
        lines: bool = False,
        dtype: Optional[Union[str, dict]] = None,
    ) -> Union[Any, pd.DataFrame]:
        """读取 JSON。

        - 默认返回 Python 对象（dict/list/...）
        - `as_dataframe=True` 时返回 DataFrame（支持 `lines=True` 读取 NDJSON）
        """
        enc = encoding or DataReader.detect_encoding(file_path)

        if as_dataframe:
            try:
                df = pd.read_json(file_path, lines=lines, dtype=dtype, encoding=enc)
                return df
            except ValueError:
                # 非表格结构，回退到常规 json.load
                pass
            except UnicodeDecodeError:
                _logger.warning(
                    f"使用编码 {enc} 读取失败，尝试 latin-1。file={file_path}"
                )
                return pd.read_json(file_path, lines=lines, dtype=dtype, encoding="latin-1")

        # 常规对象读取
        try:
            with open(file_path, "r", encoding=enc) as f:
                return json.load(f)
        except UnicodeDecodeError:
            _logger.warning(
                f"使用编码 {enc} 读取失败，尝试 latin-1。file={file_path}"
            )
            with open(file_path, "r", encoding="latin-1") as f:
                return json.load(f)

    # -------- Excel (xlsx/xls) -------- #
    @staticmethod
    def read_excel(
        file_path: str,
        sheet_name: Union[int, str, None] = 0,
        columns: Optional[Union[Sequence[str], Sequence[int], str]] = None,
        header: Union[int, None] = 0,
        dtype: Optional[Union[str, dict]] = None,
        nrows: Optional[int] = None,
        engine: Optional[str] = None,
    ) -> pd.DataFrame:
        """读取 Excel 为 DataFrame。默认第一行是列名（header=0）。"""
        read_kwargs = dict(
            io=file_path,
            sheet_name=sheet_name,
            header=header,
            dtype=dtype,
            nrows=nrows,
        )
        if engine is not None:
            read_kwargs["engine"] = engine
        if columns is not None:
            # pandas 支持 usecols 为列表/名称/Excel范围串
            read_kwargs["usecols"] = columns

        df = pd.read_excel(**read_kwargs)

        # 如果传了列索引但未用 usecols，做一次后筛
        if columns is not None and "usecols" not in read_kwargs:
            df = DataReader._normalize_columns(df, columns)
        return df

    # -------- 通用入口（可选） -------- #
    @staticmethod
    def read_any(
        file_path: str,
        kind: Optional[str] = None,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, List[str], str, Any]:
        """根据扩展名自动选择读取器。

        kind 可显式指定："csv" | "txt" | "json" | "excel"。
        未指定时根据后缀名判断（.csv/.txt/.json/.ndjson/.xlsx/.xls）。
        """
        ext = (os.path.splitext(file_path)[1] or "").lower()
        k = (kind or "").lower()

        if k in {"csv", "txt", "json", "excel"}:
            dispatch = k
        else:
            if ext in {".csv"}:
                dispatch = "csv"
            elif ext in {".txt", ".log"}:
                dispatch = "txt"
            elif ext in {".json", ".ndjson"}:
                dispatch = "json"
            elif ext in {".xlsx", ".xls"}:
                dispatch = "excel"
            else:
                raise ValueError(f"无法根据扩展名识别文件类型: {file_path}")

        if dispatch == "csv":
            return DataReader.read_csv(file_path, **kwargs)
        if dispatch == "txt":
            return DataReader.read_txt(file_path, **kwargs)
        if dispatch == "json":
            # 若是 .ndjson 默认 lines=True
            if ext == ".ndjson" and "lines" not in kwargs:
                kwargs["lines"] = True
                # as_dataframe 常用于 ndjson
            return DataReader.read_json(file_path, **kwargs)
        if dispatch == "excel":
            return DataReader.read_excel(file_path, **kwargs)

        # 理论不可达
        raise RuntimeError("未知的读取分派类型")


