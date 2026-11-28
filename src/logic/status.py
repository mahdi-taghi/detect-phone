from dataclasses import dataclass
from enum import Enum


class UserStatus(Enum):
    NO_PHONE = "No phone in hand"
    WORKING = NO_PHONE  # Compatibility with the original status name.
    PHONE_IN_HAND = "Phone in hand"
    USING_PHONE = "Likely looking at phone"


@dataclass
class StatusResult:
    status: UserStatus
    color: tuple[int, int, int]
    phone_in_hand: bool
    looking_at_phone: bool


class StatusEvaluator:
    @staticmethod
    def evaluate(phone_in_hand: bool, looking_at_phone: bool) -> StatusResult:
        if phone_in_hand and looking_at_phone:
            return StatusResult(
                status=UserStatus.USING_PHONE,
                color=(0, 0, 255),
                phone_in_hand=True,
                looking_at_phone=True,
            )

        if phone_in_hand:
            return StatusResult(
                status=UserStatus.PHONE_IN_HAND,
                color=(0, 165, 255),
                phone_in_hand=True,
                looking_at_phone=False,
            )

        return StatusResult(
            status=UserStatus.NO_PHONE,
            color=(0, 255, 0),
            phone_in_hand=False,
            looking_at_phone=False,
        )
