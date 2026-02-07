import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from schemas import CreditCardTransaction

logger = logging.getLogger(__name__)

FEATURE_ORDER = [
    "scaled_time",
    "scaled_amount",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18",
    "V19", "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27",
    "V28"
]

REQUIRED_COLUMNS = [
    "Time",
    "Amount",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18",
    "V19", "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27",
    "V28"
]

def preprocess(transaction:CreditCardTransaction,amount_scaler: RobustScaler ,time_scaler: RobustScaler) -> np.ndarray:
    """
    Docstring for preprocess
    
    :param transaction: The input transaction uploaded by the user.
    :type transaction: CreditCardTransaction
    :param amount_scaler: The pretrained amount scaler.
    :type amount_scaler: RobustScaler
    :param time_scaler: The pretrained time scaler.
    :type time_scaler: RobustScaler
    :return: The preprocessed features.
    :rtype: ndarray[_AnyShape, dtype[Any]]
    """
    logger.debug("Preprocessing the transaction")
    data = transaction.model_dump()

    #Scale the time and amount
    logger.debug("Scaling the time and amount")

    scaled_time = time_scaler.transform([[data["Time"]]])[0][0]
    scaled_amount = amount_scaler.transform([[data["Amount"]]])[0][0]

    data["scaled_time"] = scaled_time
    data["scaled_amount"] = scaled_amount

    features = np.array([[data[col] for col in FEATURE_ORDER]])

    logger.info("Returning the features")
    return features

def validate_input_file(df: pd.DataFrame) -> None:
    """
    Docstring for validate_input_file
    
    :param df: The input dataframe uploaded by the user.
    :type df: pd.DataFrame
    :return: None
    :rtype: None
    """

    logger.debug("Validating the input file")
    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        logger.error(f"Missing columns:{missing}")
        raise ValueError(f"Missing columns:{missing}")
    
def batch_preprocess(df:pd.DataFrame,amount_scaler: RobustScaler ,time_scaler: RobustScaler) -> np.ndarray:
    """
    Docstring for batch_preprocess
    
    :param df: The input dataframe uploaded by the user.
    :type df: pd.DataFrame
    :param amount_scaler: The pretrained amount scaler.
    :type amount_scaler: RobustScaler
    :param time_scaler: The pretrained time scaler.
    :type time_scaler: RobustScaler
    :return: The preprocessed features.
    :rtype: ndarray[_AnyShape, dtype[Any]]
    """


    logger.info("Batch preprocessing the input file")

    #Scale the time and amount
    logger.debug("Scaling the time and amount")

    df["scaled_time"] = time_scaler.transform(df[["Time"]])
    df["scaled_amount"] = amount_scaler.transform(df[["Amount"]])

    #Drop the original time and amount columns
    logger.debug("Dropping the original time and amount columns")
    df.drop(["Time","Amount"],axis=1,inplace=True)

    logger.info("Returning the features")
    return df[FEATURE_ORDER].values